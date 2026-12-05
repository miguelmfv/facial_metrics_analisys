from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCIAS = ["relative_path", "file_name", "frame_id", "source_type"]

CLASSES = ["oval", "redondo", "quadrado", "coracao", "losango", "triangular", "alongado"]

DESCRITORES = [
    "testa_maca",
    "mandib_maca",
    "queixo_mandib",
    "area_ret",
    "circularidade",
    "ang_mand",
    "ang_queixo",
]

PERCENTIS = {
    "testa_alta": ("testa_maca", 0.50),
    "testa_muito_alta": ("testa_maca", 0.65),
    "testa_baixa": ("testa_maca", 0.35),
    "mandib_alta": ("mandib_maca", 0.65),
    "mandib_muito_alta": ("mandib_maca", 0.80),
    "mandib_baixa": ("mandib_maca", 0.35),
    "queixo_estreito": ("queixo_mandib", 0.30),
    "retangular": ("area_ret", 0.65),
    "curvo": ("circularidade", 0.70),
    "mandib_angulosa": ("ang_mand", 0.30),
    "mandib_afunilada": ("ang_mand", 0.70),
    "queixo_pontudo": ("ang_queixo", 0.30),
    "queixo_largo": ("ang_queixo", 0.70),
}

GRUPOS_PLAUSIVEIS = {
    "longo": ["alongado", "oval", "coracao", "losango"],
    "medio": ["oval", "quadrado", "redondo", "coracao", "losango"],
    "largo_curto": ["redondo", "quadrado", "triangular", "coracao"],
}

EQUIVALENTES = {
    "losango": "diamante",
    "oval": "oval",
    "quadrado": "quadrado",
    "redondo": "redondo",
}


def carregar(entrada, prefixo):
    arquivos = sorted(glob.glob(str(Path(entrada) / f"{prefixo}-*.csv")))
    if not arquivos:
        raise SystemExit(f"Nenhum CSV '{prefixo}-*.csv' em '{entrada}'.")
    partes = []
    for a in arquivos:
        p = pd.read_csv(a)
        if len(p):
            p["arquivo_fi"] = Path(a).name
            partes.append(p)
    d = pd.concat(partes, ignore_index=True)
    faltando = [c for c in DESCRITORES + ["fi"] if c not in d.columns]
    if faltando:
        raise SystemExit(f"Colunas ausentes nos CSVs de FI: {faltando}")
    print(f"entrada: {len(partes)} arquivos com linhas, {len(d)} rostos")
    return d


def escala(serie):
    iqr = float(serie.quantile(0.75) - serie.quantile(0.25))
    return iqr if iqr > 0 else float(serie.std()) or 1.0


def calibrar(d):
    lim = {
        nome: {
            "coluna": coluna,
            "percentil": q,
            "valor": float(d[coluna].quantile(q)),
            "escala": escala(d[coluna]),
        }
        for nome, (coluna, q) in PERCENTIS.items()
    }
    lim["_fi"] = {"coluna": "fi", "percentil": 0.0, "valor": 0.0, "escala": escala(d["fi"])}
    return lim


def pontuar(f, lim):
    s = {c: 0 for c in CLASSES}
    suave = {c: 0.0 for c in CLASSES}

    def forca(nome, sentido):
        r = lim[nome]
        x = f[r["coluna"]]
        esc = r.get("escala") or 1.0
        bruto = (x - r["valor"]) if sentido == "cima" else (r["valor"] - x)
        return float(np.clip(bruto / esc, 0.0, 1.0))

    def cima(nome):
        return f[lim[nome]["coluna"]] >= lim[nome]["valor"]

    def baixo(nome):
        return f[lim[nome]["coluna"]] <= lim[nome]["valor"]

    def aplicar(efeitos, intensidade):
        for c, w in efeitos.items():
            s[c] += w
            suave[c] += w * intensidade

    fi = f["fi"]
    esc_fi = lim.get("_fi", {}).get("escala") or 1.0
    if fi >= 90:
        aplicar({"alongado": 2, "oval": 1}, float(np.clip((fi - 90) / esc_fi, 0.0, 1.0)))
    elif fi >= 85:
        aplicar({"oval": 2}, float(np.clip((fi - 85) / esc_fi, 0.0, 1.0)))
    else:
        aplicar({"redondo": 1, "quadrado": 1}, float(np.clip((85 - fi) / esc_fi, 0.0, 1.0)))

    if cima("mandib_alta") and cima("testa_alta"):
        aplicar({"quadrado": 2, "redondo": 1}, min(forca("mandib_alta", "cima"), forca("testa_alta", "cima")))

    if baixo("mandib_baixa") and cima("testa_muito_alta"):
        aplicar({"coracao": 2}, min(forca("mandib_baixa", "baixo"), forca("testa_muito_alta", "cima")))

    if baixo("testa_baixa") and baixo("mandib_baixa"):
        aplicar({"losango": 2}, min(forca("testa_baixa", "baixo"), forca("mandib_baixa", "baixo")))

    if cima("mandib_muito_alta") and baixo("testa_baixa"):
        aplicar({"triangular": 2}, min(forca("mandib_muito_alta", "cima"), forca("testa_baixa", "baixo")))

    if baixo("queixo_estreito"):
        aplicar({"coracao": 1, "losango": 1}, forca("queixo_estreito", "baixo"))

    if cima("retangular"):
        aplicar({"quadrado": 1}, forca("retangular", "cima"))

    if cima("curvo"):
        aplicar({"redondo": 1, "oval": 1}, forca("curvo", "cima"))

    if baixo("queixo_pontudo"):
        aplicar({"losango": 1, "coracao": 1, "oval": 1}, forca("queixo_pontudo", "baixo"))

    if cima("queixo_largo"):
        aplicar({"redondo": 1, "quadrado": 1}, forca("queixo_largo", "cima"))

    if baixo("mandib_angulosa"):
        aplicar({"quadrado": 1}, forca("mandib_angulosa", "baixo"))

    if cima("mandib_afunilada"):
        aplicar({"losango": 1}, forca("mandib_afunilada", "cima"))

    return s, suave


def rotular(f, lim, restringir):
    s, suave = pontuar(f, lim)
    grupo = f.get("grupo_fi", "")
    if restringir and grupo in GRUPOS_PLAUSIVEIS:
        permitidas = GRUPOS_PLAUSIVEIS[grupo]
        s = {c: (v if c in permitidas else 0) for c, v in s.items()}
        suave = {c: (v if c in permitidas else 0.0) for c, v in suave.items()}

    ranked = sorted(s.items(), key=lambda x: (-x[1], -suave[x[0]], CLASSES.index(x[0])))
    (primeiro, p1), (segundo, p2) = ranked[0], ranked[1]
    total = sum(s.values()) or 1
    return {
        "rotulo_primario": primeiro,
        "rotulo_secundario": segundo,
        "confianca": p1 / total,
        "margem": (p1 - p2) / p1 if p1 else 0.0,
        "empate_no_topo": int(p1 == p2),
        "desempate_suave": round(suave[primeiro] - suave[segundo], 4),
        **{f"score_{c}": s[c] for c in CLASSES},
        **{f"suave_{c}": round(suave[c], 4) for c in CLASSES},
    }


def relatorio(out):
    print("\n== distribuicao da rotulagem nova ==")
    for k, v in out["rotulo_primario"].value_counts().items():
        print(f"  {k:12s} {v:4d}  ({v / len(out) * 100:4.1f}%)")
    print(
        f"\nconfianca mediana {out.confianca.median():.3f} | "
        f"margem mediana {out.margem.median():.3f} | "
        f"empates de score inteiro resolvidos pelo score suave: "
        f"{int(out.empate_no_topo.sum())} ({int((out.desempate_suave == 0).sum())} sem solucao)"
    )

    if "source_type" not in out.columns:
        return

    print("\n== rotulo novo (linhas) x rotulo antigo (colunas) ==")
    print(pd.crosstab(out["rotulo_primario"], out["source_type"]))

    comp = out[out["source_type"].isin(EQUIVALENTES.values())].copy()
    if not len(comp):
        return
    comp["novo_equiv"] = comp["rotulo_primario"].map(EQUIVALENTES)
    comp["sec_equiv"] = comp["rotulo_secundario"].map(EQUIVALENTES)
    nas_4 = comp["novo_equiv"].notna()
    conc1 = (comp.loc[nas_4, "novo_equiv"] == comp.loc[nas_4, "source_type"]).mean()
    conc2 = (
        (comp["novo_equiv"] == comp["source_type"])
        | (comp["sec_equiv"] == comp["source_type"])
    ).mean()
    print("\n== concordancia com a rotulagem antiga ==")
    print(f"  top-1  {conc1:.3f}  (nas {int(nas_4.sum())} linhas que cairam numa das 4 classes comuns)")
    print(f"  top-2  {conc2:.3f}  (sobre as {len(comp)} linhas com rotulo antigo)")
    print(f"  acaso  0.250")
    print(f"  fora das 4 classes comuns: {int((~nas_4).sum())} linhas")


def executar(entrada, prefixo, saida, restringir, limiares_json, salvar_limiares):
    d = carregar(entrada, prefixo)

    if limiares_json:
        lim = json.loads(Path(limiares_json).read_text(encoding="utf-8"))
        print(f"limiares carregados de {limiares_json}")
    else:
        lim = calibrar(d)
        print("limiares calibrados nos percentis desta base")

    R = pd.DataFrame([rotular(r, lim, restringir) for _, r in d.iterrows()])
    refs = [c for c in REFERENCIAS + ["arquivo_fi", "grupo_fi"] if c in d.columns]
    features = [c for c in d.columns if c not in refs and c != "formatos_provaveis"]
    out = pd.concat(
        [d[refs].reset_index(drop=True), R, d[features].reset_index(drop=True)], axis=1
    )

    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    destino = saida / "faces-rotulagem-preliminar.csv"
    out.to_csv(destino, index=False)

    pasta = saida / "rotulos"
    pasta.mkdir(exist_ok=True)
    for classe in CLASSES:
        out[out["rotulo_primario"] == classe].to_csv(pasta / f"faces-{classe}.csv", index=False)

    if salvar_limiares:
        Path(salvar_limiares).parent.mkdir(parents=True, exist_ok=True)
        Path(salvar_limiares).write_text(
            json.dumps(lim, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print("\n== limiares em uso ==")
    for nome, v in lim.items():
        print(f"  {nome:18s} {v['coluna']:14s} p{int(v['percentil'] * 100):02d} = {v['valor']:.4f}")

    relatorio(out)
    print(f"\n-> {destino}")
    print(f"-> {pasta}/faces-<classe>.csv")
    if salvar_limiares:
        print(f"-> {salvar_limiares}")


def main():
    p = argparse.ArgumentParser(
        description="Rotulagem preliminar de formato de rosto a partir dos CSVs de FI."
    )
    p.add_argument("--entrada", default="resultados/fi")
    p.add_argument("--prefixo", default="faces-fi")
    p.add_argument("--saida", default="resultados/rotulagem")
    p.add_argument("--restringir-ao-grupo", action="store_true")
    p.add_argument("--limiares")
    p.add_argument("--salvar-limiares")
    a = p.parse_args()
    executar(a.entrada, a.prefixo, a.saida, a.restringir_ao_grupo, a.limiares, a.salvar_limiares)


if __name__ == "__main__":
    main()
