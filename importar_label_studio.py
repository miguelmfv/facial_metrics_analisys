from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import unquote

import pandas as pd

CLASSES = ["oval", "redondo", "quadrado", "coracao", "losango", "triangular", "alongado"]

EQUIVALENTES = {
    "losango": "diamante",
    "oval": "oval",
    "quadrado": "quadrado",
    "redondo": "redondo",
}


def escolhas(v):
    if isinstance(v, dict):
        v = v.get("choices", [])
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        return [str(x) for x in v if x]
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return []
    return [str(v)]


def escalar(v):
    c = escolhas(v)
    return c[0] if len(c) == 1 else ("|".join(c) if c else None)


def lista(v):
    return "|".join(escolhas(v))


def caminho_da_tarefa(t):
    if t.get("relative_path"):
        return str(t["relative_path"]).replace("\\", "/")
    img = str(t.get("image", ""))
    if "?d=" in img:
        return unquote(img.split("?d=", 1)[1])
    return ""


def ler_export(caminho):
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if isinstance(dados, dict):
        dados = [dados]
    linhas = []
    for t in dados:
        if "annotations" in t or "data" in t:
            raise SystemExit(
                "Este arquivo parece ser o export JSON completo. "
                "Exporte em JSON-MIN, ou passe --formato-completo."
            )
        linhas.append(
            {
                "relative_path": caminho_da_tarefa(t),
                "rotulo_validado": escalar(t.get("formato")),
                "qualidade": lista(t.get("qualidade")),
                "annotator": t.get("annotator"),
                "lead_time": t.get("lead_time"),
            }
        )
    return pd.DataFrame(linhas)


def ler_export_completo(caminho):
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    linhas = []
    for t in dados:
        data = t.get("data", {})
        anots = t.get("annotations") or []
        escolhas = {}
        for a in anots:
            if a.get("was_cancelled"):
                continue
            for r in a.get("result", []):
                if r.get("type") == "choices":
                    escolhas[r["from_name"]] = r["value"].get("choices", [])
        if not escolhas:
            continue
        linhas.append(
            {
                "relative_path": caminho_da_tarefa(data),
                "rotulo_validado": escalar(escolhas.get("formato")),
                "qualidade": lista(escolhas.get("qualidade")),
                "annotator": (anots[0].get("completed_by") if anots else None),
                "lead_time": (anots[0].get("lead_time") if anots else None),
            }
        )
    return pd.DataFrame(linhas)


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    n = len(a)
    if n == 0 or len(cats) < 2:
        return float("nan")
    po = (a.values == b.values).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def executar(export, preliminar, saida, imagens_raiz, copiar, formato_completo):
    L = ler_export_completo(export) if formato_completo else ler_export(export)
    L = L[L["relative_path"].astype(bool)]
    P = pd.read_csv(preliminar)

    antes = len(L)
    L = L.drop_duplicates("relative_path", keep="last")
    if len(L) < antes:
        print(f"aviso: {antes - len(L)} anotacoes duplicadas, mantida a ultima de cada imagem")

    out = P.merge(L, on="relative_path", how="inner", suffixes=("", "_ls"))
    orfas = set(L["relative_path"]) - set(P["relative_path"])
    print(f"anotacoes lidas: {len(L)} | casadas com a preliminar: {len(out)}")
    if orfas:
        print(f"aviso: {len(orfas)} anotacoes sem linha na preliminar (ex.: {sorted(orfas)[:2]})")
    nao_revisadas = len(P) - len(out)
    if nao_revisadas:
        print(f"aviso: {nao_revisadas} linhas da preliminar ainda sem anotacao")
    if not len(out):
        raise SystemExit("Nenhuma anotacao casou com a rotulagem preliminar.")

    descartar = out["qualidade"].fillna("").str.contains("descartar") | (
        out["rotulo_validado"] == "indefinido"
    )
    validas = out[~descartar].copy()
    fora = out[descartar].copy()

    saida = Path(saida)
    (saida / "classes").mkdir(parents=True, exist_ok=True)
    out.to_csv(saida / "faces-validado.csv", index=False)
    fora.to_csv(saida / "faces-descartados.csv", index=False)
    for classe in sorted(validas["rotulo_validado"].dropna().unique()):
        validas[validas["rotulo_validado"] == classe].to_csv(
            saida / "classes" / f"faces-{classe}.csv", index=False
        )

    print(f"\n== rotulagem validada ==")
    for k, v in validas["rotulo_validado"].value_counts().items():
        print(f"  {k:12s} {v:4d}  ({v / len(validas) * 100:4.1f}%)")
    print(f"  descartados  {len(fora):4d}")

    marcadas = out[out["qualidade"].fillna("") != ""]
    if len(marcadas):
        print(f"\n== marcadores de qualidade ==")
        for m in sorted({x for s in marcadas["qualidade"] for x in s.split("|") if x}):
            print(f"  {m:26s} {int(out['qualidade'].fillna('').str.contains(m, regex=False).sum()):4d}")

    print(f"\n== quanto a regra acertou, medida contra voce ==")
    conc = (validas["rotulo_primario"] == validas["rotulo_validado"]).mean()
    top2 = (
        (validas["rotulo_primario"] == validas["rotulo_validado"])
        | (validas["rotulo_secundario"] == validas["rotulo_validado"])
    ).mean()
    print(f"  preliminar top-1  {conc:.3f}")
    print(f"  preliminar top-2  {top2:.3f}")
    print(f"  kappa             {kappa(validas['rotulo_primario'], validas['rotulo_validado']):.3f}")

    if "source_type" in validas.columns:
        eq = validas["rotulo_validado"].map(EQUIVALENTES)
        nas4 = eq.notna()
        if nas4.any():
            print(f"\n== quanto a pasta do dataset acertou, medida contra voce ==")
            print(f"  concordancia  {(eq[nas4] == validas.loc[nas4, 'source_type']).mean():.3f} "
                  f"sobre {int(nas4.sum())} linhas")
        print(f"\n== seu rotulo (linhas) x pasta do dataset (colunas) ==")
        print(pd.crosstab(validas["rotulo_validado"], validas["source_type"]))

    if copiar:
        raiz = Path(imagens_raiz)
        destino = saida / "imagens"
        copiadas = faltando = 0
        for _, r in validas.iterrows():
            origem = raiz / r["relative_path"]
            if not origem.exists():
                faltando += 1
                continue
            pasta = destino / str(r["rotulo_validado"])
            pasta.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origem, pasta / origem.name)
            copiadas += 1
        print(f"\nimagens copiadas: {copiadas} -> {destino}")
        if faltando:
            print(f"aviso: {faltando} imagens nao encontradas em {raiz}")

    print(f"\n-> {saida / 'faces-validado.csv'}")
    print(f"-> {saida / 'classes'}/faces-<classe>.csv")
    print(f"-> {saida / 'faces-descartados.csv'}")


def main():
    p = argparse.ArgumentParser(
        description="Junta o export do Label Studio com a rotulagem preliminar e separa por classe."
    )
    p.add_argument("--export", required=True)
    p.add_argument("--preliminar", default="resultados/rotulagem/faces-rotulagem-preliminar.csv")
    p.add_argument("--saida", default="resultados/validado")
    p.add_argument("--imagens-raiz", default="C:/Users/migue/OneDrive/Área de Trabalho")
    p.add_argument("--copiar-imagens", dest="copiar", action="store_true")
    p.add_argument("--formato-completo", action="store_true")
    a = p.parse_args()
    executar(a.export, a.preliminar, a.saida, a.imagens_raiz, a.copiar, a.formato_completo)


if __name__ == "__main__":
    main()
