from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def executar(landmarks, validado, saida, minimo, manter_descartados):
    o = pd.read_csv(landmarks)
    v = pd.read_csv(validado)

    q = v["qualidade"].fillna("")
    descartar = q.str.contains("descartar") | (v["rotulo_validado"] == "indefinido")
    if not manter_descartados:
        v = v[~descartar]
        print(f"removidas {int(descartar.sum())} linhas (descartar/indefinido)")

    cols = ["relative_path", "rotulo_validado", "qualidade", "fi", "grupo_fi"]
    d = o.merge(v[cols], on="relative_path", how="inner")
    faltando = len(v) - len(d)
    if faltando:
        print(f"aviso: {faltando} linhas rotuladas sem landmarks correspondentes")

    contagem = d["rotulo_validado"].value_counts()
    raras = contagem[contagem < minimo]
    if len(raras):
        print(f"removidas as classes com menos de {minimo} exemplos: {dict(raras)}")
        d = d[~d["rotulo_validado"].isin(raras.index)]

    if not any(c.startswith("ct_") for c in d.columns):
        raise SystemExit("O CSV de landmarks nao tem colunas ct_*; build() nao vai funcionar.")

    Path(saida).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(saida, index=False)

    print(f"\n{len(d)} rostos, {d.shape[1]} colunas")
    print(d["rotulo_validado"].value_counts().to_string())
    print(f"\n-> {saida}")
    print("\ntreine com:")
    print(f"  python legado/modelo_formato_rosto.py {saida} --alvo rotulo_validado \\")
    print("      --saida modelos/modelo_formato_rosto_rotulagem_manual.joblib")


def main():
    p = argparse.ArgumentParser(
        description="Junta os landmarks originais com a rotulagem validada, pronto para o treino."
    )
    p.add_argument("--landmarks", default="arquivos_csv/faces-formato-rosto-classificado.csv")
    p.add_argument("--validado", default="resultados/validado/faces-validado.csv")
    p.add_argument("--saida", default="arquivos_csv/faces-rotulagem-manual.csv")
    p.add_argument("--minimo", type=int, default=10)
    p.add_argument("--manter-descartados", action="store_true")
    a = p.parse_args()
    executar(a.landmarks, a.validado, a.saida, a.minimo, a.manter_descartados)


if __name__ == "__main__":
    main()
