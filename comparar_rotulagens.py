from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from sklearn.metrics import make_scorer
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAPA_ANTIGO = {"diamante": "losango", "oval": "oval", "quadrado": "quadrado", "redondo": "redondo"}

NAO_FEATURE = {
    "relative_path", "file_name", "frame_id", "source_type", "arquivo_fi", "grupo_fi",
    "rotulo_primario", "rotulo_secundario", "confianca", "margem", "empate_no_topo",
    "desempate_suave", "rotulo_validado", "qualidade", "annotator", "lead_time",
    "formatos_provaveis",
}

ABSOLUTAS = {"altura_nasio_gnatio", "largura_bizigomatica"}


def features(d, com_absolutas):
    cols = [c for c in d.columns if c not in NAO_FEATURE and not c.startswith(("score_", "suave_"))]
    if not com_absolutas:
        cols = [c for c in cols if c not in ABSOLUTAS]
    return cols


def eta2(d, cols, rotulo):
    g = d[rotulo]
    out = {}
    for c in cols:
        x = pd.to_numeric(d[c], errors="coerce")
        m = x.notna() & g.notna()
        if m.sum() < 10:
            continue
        xv, gv = x[m], g[m]
        total = float(((xv - xv.mean()) ** 2).sum())
        if total <= 0:
            continue
        entre = sum(len(s) * (s.mean() - xv.mean()) ** 2 for _, s in xv.groupby(gv))
        out[c] = entre / total
    return pd.Series(out).sort_values(ascending=False)


def avaliar(X, y, semente, nome):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=semente)
    linhas = []
    modelos = {
        "floresta": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, random_state=semente, n_jobs=-1
        ),
        "logistica": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=4000, C=1.0, random_state=semente)
        ),
        "maioria": DummyClassifier(strategy="most_frequent"),
        "sorteio": DummyClassifier(strategy="stratified", random_state=semente),
    }
    marcadores = {
        "acuracia": "accuracy",
        "kappa": make_scorer(cohen_kappa_score),
        "f1_macro": "f1_macro",
    }
    for chave, mod in modelos.items():
        r = cross_validate(mod, X, y, cv=cv, scoring=marcadores, n_jobs=-1)
        linhas.append(
            {
                "rotulagem": nome,
                "modelo": chave,
                "n": len(y),
                "classes": y.nunique(),
                "acuracia": r["test_acuracia"].mean(),
                "acuracia_dp": r["test_acuracia"].std(),
                "kappa": r["test_kappa"].mean(),
                "kappa_dp": r["test_kappa"].std(),
                "f1_macro": r["test_f1_macro"].mean(),
            }
        )
    return pd.DataFrame(linhas)


def matriz_png(y, p, titulo, caminho):
    cls = sorted(set(y) | set(p))
    m = confusion_matrix(y, p, labels=cls)
    mn = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(cls), 0.9 + 0.9 * len(cls)))
    ax.imshow(mn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cls)), cls, rotation=45, ha="right")
    ax.set_yticks(range(len(cls)), cls)
    ax.set_xlabel("previsto")
    ax.set_ylabel("rótulo humano")
    ax.set_title(titulo, fontsize=10)
    for i in range(len(cls)):
        for j in range(len(cls)):
            ax.text(
                j, i, f"{m[i, j]}", ha="center", va="center", fontsize=9,
                color="white" if mn[i, j] > 0.55 else "black",
            )
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def distribuicoes_png(d, caminho):
    antigo = d["source_type"].map(MAPA_ANTIGO).value_counts()
    regra = d["rotulo_primario"].value_counts()
    humano = d["rotulo_validado"].value_counts()
    cls = sorted(set(antigo.index) | set(regra.index) | set(humano.index))
    x = np.arange(len(cls))
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (nome, s) in enumerate(
        [("pasta do dataset", antigo), ("regra preliminar", regra), ("você (Label Studio)", humano)]
    ):
        ax.bar(x + (i - 1) * 0.27, [s.get(c, 0) for c in cls], 0.27, label=nome)
    ax.set_xticks(x, cls, rotation=20)
    ax.set_ylabel("rostos")
    ax.set_title("Distribuição das três rotulagens", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def executar(entrada, saida, semente, usar_absolutas):
    d = pd.read_csv(entrada)
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)

    descartar = d["qualidade"].fillna("").str.contains("descartar") | (
        d["rotulo_validado"] == "indefinido"
    )
    v = d[~descartar].copy()
    print(f"linhas no CSV: {len(d)} | validas: {len(v)} | descartadas: {int(descartar.sum())}")

    print("\n=============== 1. as tres rotulagens ===============")
    for nome, s in [
        ("pasta do dataset", v["source_type"].map(MAPA_ANTIGO)),
        ("regra preliminar", v["rotulo_primario"]),
        ("voce (verdade)", v["rotulo_validado"]),
    ]:
        c = s.value_counts()
        print(f"  {nome:18s} {len(c)} classes | " + "  ".join(f"{k} {x}" for k, x in c.items()))

    comum = sorted(set(MAPA_ANTIGO.values()))
    sub = v[v["rotulo_validado"].isin(comum) & v["source_type"].isin(MAPA_ANTIGO)].copy()
    sub["antigo"] = sub["source_type"].map(MAPA_ANTIGO)
    print(f"\n=============== 2. comparacao justa: mesmas {len(sub)} linhas, mesmas 4 classes ===============")
    print("  (so as linhas em que voce escolheu uma das 4 classes que a pasta tambem sabe nomear)")
    for nome, col in [("pasta do dataset", "antigo"), ("regra preliminar", "rotulo_primario")]:
        ac = (sub[col] == sub["rotulo_validado"]).mean()
        kp = cohen_kappa_score(sub["rotulo_validado"], sub[col])
        print(f"  {nome:18s} acuracia {ac:.3f} | kappa {kp:.3f}")
    maioria = sub["rotulo_validado"].value_counts(normalize=True).iloc[0]
    print(f"  {'chute na maioria':18s} acuracia {maioria:.3f} | kappa 0.000")

    print(f"\n=============== 3. a regra contra voce, nas {len(v)} linhas e 7 classes ===============")
    ac1 = (v["rotulo_primario"] == v["rotulo_validado"]).mean()
    ac2 = (
        (v["rotulo_primario"] == v["rotulo_validado"])
        | (v["rotulo_secundario"] == v["rotulo_validado"])
    ).mean()
    print(f"  top-1 {ac1:.3f} | top-2 {ac2:.3f} | kappa {cohen_kappa_score(v['rotulo_validado'], v['rotulo_primario']):.3f}")
    print("\n  por classe (como voce rotulou):")
    print(f"  {'classe':12s} {'n':>4s} {'recall':>7s} {'precisao':>9s}")
    for c in sorted(v["rotulo_validado"].unique()):
        n = int((v["rotulo_validado"] == c).sum())
        rec = (v.loc[v["rotulo_validado"] == c, "rotulo_primario"] == c).mean()
        prev = int((v["rotulo_primario"] == c).sum())
        pre = (v.loc[v["rotulo_primario"] == c, "rotulo_validado"] == c).mean() if prev else np.nan
        print(f"  {c:12s} {n:4d} {rec:7.3f} {pre:9.3f}")

    print("\n=============== 4. vies de ancoragem da pre-anotacao ===============")
    aceitou = v["rotulo_primario"] == v["rotulo_validado"]
    print(f"  voce manteve a sugestao em {aceitou.mean():.1%} das imagens")
    print(f"  tempo mediano: manteve {v.loc[aceitou, 'lead_time'].median():.1f}s | trocou {v.loc[~aceitou, 'lead_time'].median():.1f}s")
    rapidas = v["lead_time"] < 6
    print(f"  decididas em menos de 6s: {int(rapidas.sum())} ({rapidas.mean():.1%}), e nessas voce manteve {aceitou[rapidas].mean():.1%}")
    print("  por margem da regra:")
    faixa = pd.cut(v["margem"], [-0.01, 0.001, 0.34, 0.67, 1.01],
                   labels=["empate", "baixa", "media", "alta"])
    for f, g in v.groupby(faixa, observed=True):
        print(f"    {str(f):8s} n={len(g):3d}  manteve {(g['rotulo_primario'] == g['rotulo_validado']).mean():.3f}")

    print("\n=============== 5. qualidade das imagens ===============")
    q = v["qualidade"].fillna("")
    for m in ["pose ruim", "cabelo cobre o contorno", "oclusao"]:
        print(f"  {m:26s} {int(q.str.contains(m, regex=False).sum()):4d}  ({q.str.contains(m, regex=False).mean():.1%})")
    limpas = v[q == ""]
    print(f"  sem nenhuma marca         {len(limpas):4d}  ({len(limpas) / len(v):.1%})")
    if len(limpas) > 30:
        print(f"  a regra acerta {(limpas['rotulo_primario'] == limpas['rotulo_validado']).mean():.3f} nas limpas "
              f"vs {(v.loc[q != '', 'rotulo_primario'] == v.loc[q != '', 'rotulo_validado']).mean():.3f} nas marcadas")

    cols = features(v, usar_absolutas)
    print(f"\n=============== 6. as features separam qual rotulagem melhor? ===============")
    print(f"  {len(cols)} features{'' if usar_absolutas else ' (sem as absolutas em pixel)'}")
    e_antigo = eta2(sub, cols, "antigo")
    e_novo = eta2(sub, cols, "rotulo_validado")
    comp = pd.DataFrame({"eta2_pasta": e_antigo, "eta2_voce": e_novo}).dropna()
    comp["ganho"] = comp["eta2_voce"] - comp["eta2_pasta"]
    print(f"  medidas nas mesmas {len(sub)} linhas e 4 classes, para ser comparavel")
    print(f"  eta2 medio: pasta {comp['eta2_pasta'].mean():.4f} | voce {comp['eta2_voce'].mean():.4f}")
    print(f"  features em que a sua rotulagem separa melhor: {int((comp['ganho'] > 0).sum())}/{len(comp)}")
    print("\n  top 10 pela sua rotulagem:")
    print(comp.sort_values("eta2_voce", ascending=False).head(10).round(4).to_string())
    comp.sort_values("eta2_voce", ascending=False).to_csv(saida / "eta2-comparacao.csv")

    print(f"\n=============== 7. o teste que importa: treinar nas duas rotulagens ===============")
    Xs = sub[cols].apply(pd.to_numeric, errors="coerce").fillna(sub[cols].apply(pd.to_numeric, errors="coerce").median())
    r = pd.concat(
        [
            avaliar(Xs, sub["antigo"], semente, "pasta do dataset (4 cls)"),
            avaliar(Xs, sub["rotulo_validado"], semente, "voce, 4 cls iguais"),
        ],
        ignore_index=True,
    )
    Xv = v[cols].apply(pd.to_numeric, errors="coerce")
    Xv = Xv.fillna(Xv.median())
    r = pd.concat([r, avaliar(Xv, v["rotulo_validado"], semente, "voce, todas as classes")], ignore_index=True)
    print("  5-fold estratificado x 4 repeticoes, as mesmas features nos tres casos\n")
    print(r.round(3).to_string(index=False))
    r.to_csv(saida / "comparacao-treino.csv", index=False)

    print("\n  kappa e o numero a olhar: ele desconta o acerto por acaso,")
    print("  entao compara rotulagens com numeros de classe diferentes de forma honesta.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=semente)
    flor = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=semente, n_jobs=-1)
    matriz_png(sub["antigo"], cross_val_predict(flor, Xs, sub["antigo"], cv=cv, n_jobs=-1),
               "treino na pasta do dataset", saida / "matriz-pasta.png")
    matriz_png(sub["rotulo_validado"], cross_val_predict(flor, Xs, sub["rotulo_validado"], cv=cv, n_jobs=-1),
               "treino na sua rotulagem (4 classes)", saida / "matriz-voce-4cls.png")
    matriz_png(v["rotulo_validado"], cross_val_predict(flor, Xv, v["rotulo_validado"], cv=cv, n_jobs=-1),
               "treino na sua rotulagem (todas)", saida / "matriz-voce-tudo.png")
    matriz_png(v["rotulo_validado"], v["rotulo_primario"],
               "regra preliminar vs você", saida / "matriz-regra.png")
    distribuicoes_png(v, saida / "distribuicoes.png")

    (saida / "resumo.json").write_text(
        json.dumps(
            {
                "n_total": int(len(d)),
                "n_validas": int(len(v)),
                "n_subconjunto_4cls": int(len(sub)),
                "features_usadas": cols,
                "regra_top1": float(ac1),
                "regra_top2": float(ac2),
                "regra_kappa": float(cohen_kappa_score(v["rotulo_validado"], v["rotulo_primario"])),
                "manteve_sugestao": float(aceitou.mean()),
                "eta2_medio_pasta": float(comp["eta2_pasta"].mean()),
                "eta2_medio_voce": float(comp["eta2_voce"].mean()),
                "treino": r.to_dict("records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n-> {saida}/comparacao-treino.csv")
    print(f"-> {saida}/eta2-comparacao.csv")
    print(f"-> {saida}/resumo.json")
    print(f"-> {saida}/*.png")


def main():
    p = argparse.ArgumentParser(
        description="Compara a pasta do dataset, a regra preliminar e a sua rotulagem do Label Studio."
    )
    p.add_argument("--entrada", default="resultados/validado/faces-validado.csv")
    p.add_argument("--saida", default="resultados/comparacao")
    p.add_argument("--semente", type=int, default=42)
    p.add_argument("--com-absolutas", dest="usar_absolutas", action="store_true")
    a = p.parse_args()
    executar(a.entrada, a.saida, a.semente, a.usar_absolutas)


if __name__ == "__main__":
    main()
