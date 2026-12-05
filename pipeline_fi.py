from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "features_faciais",
    Path(__file__).resolve().parent / "src" / "vizo_rosto" / "features_faciais.py",
)
features_faciais = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(features_faciais)

REFERENCIAS = ["relative_path", "file_name", "frame_id", "source_type"]

GRUPOS_3 = {
    "longo": ["alongado", "oval", "coracao", "losango"],
    "medio": ["oval", "quadrado", "redondo", "coracao", "losango"],
    "largo_curto": ["redondo", "quadrado", "triangulo", "coracao"],
}

GRUPOS_5 = {
    "hiperleptoprosopo": ["alongado", "oval", "losango"],
    "leptoprosopo": ["alongado", "oval", "coracao", "losango"],
    "mesoprosopo": ["oval", "quadrado", "redondo", "coracao", "losango"],
    "euriprosopo": ["redondo", "quadrado", "triangulo", "coracao"],
    "hipereuriprosopo": ["redondo", "quadrado", "triangulo"],
}


def grupo_3(fi):
    if not np.isfinite(fi):
        return "indefinido"
    if fi >= 90:
        return "longo"
    if fi >= 85:
        return "medio"
    return "largo_curto"


def grupo_5(fi):
    if not np.isfinite(fi):
        return "indefinido"
    if fi >= 95:
        return "hiperleptoprosopo"
    if fi >= 90:
        return "leptoprosopo"
    if fi >= 85:
        return "mesoprosopo"
    if fi >= 80:
        return "euriprosopo"
    return "hipereuriprosopo"


def medidas_antropometricas(row):
    ff = features_faciais
    face = ff.pts(row, "ct_face", 36)
    le = ff.pts(row, "ct_leftEye", 16)
    re = ff.pts(row, "ct_rightEye", 16)
    bridge = ff.pts(row, "ct_noseBridge", 2)

    c_le, c_re = le.mean(0), re.mean(0)
    d = c_le - c_re
    th = np.arctan2(d[1], d[0])
    if abs(th) > np.pi / 2:
        th -= np.sign(th) * np.pi
    R = np.array([[np.cos(-th), -np.sin(-th)], [np.sin(-th), np.cos(-th)]])
    center = (c_le + c_re) / 2
    rot = lambda p: (p - center) @ R.T
    face, le, re, bridge = map(rot, (face, le, re, bridge))

    y_nasio = bridge[:, 1].min()
    y_gnatio = face[:, 1].max()
    y_olho = np.vstack([le, re])[:, 1].mean()
    altura = y_gnatio - y_nasio
    largura = ff.width_at(face, y_olho)
    return {
        "altura_nasio_gnatio": altura,
        "largura_bizigomatica": largura,
        "fi": altura / largura * 100 if largura and np.isfinite(largura) else np.nan,
    }


def executar(csv, saida, prefixo, fonte_fi, faixas):
    df, X = features_faciais.build(csv)
    df = df.reset_index(drop=True)
    X = X.reset_index(drop=True)

    extras = pd.DataFrame(index=df.index)
    if fonte_fi == "antropometrico":
        A = pd.DataFrame([medidas_antropometricas(r) for _, r in df.iterrows()])
        fi = A["fi"]
        extras = A[["altura_nasio_gnatio", "largura_bizigomatica"]]
    elif fonte_fi == "csv":
        if "height_to_width_ratio" not in df.columns:
            raise SystemExit(f"O CSV '{csv}' nao tem a coluna 'height_to_width_ratio'.")
        fi = pd.to_numeric(df["height_to_width_ratio"], errors="coerce") * 100
    else:
        fi = X["h_w"] * 100

    grupos = GRUPOS_3 if faixas == 3 else GRUPOS_5
    classificar = grupo_3 if faixas == 3 else grupo_5

    refs = df[[c for c in REFERENCIAS if c in df.columns]].copy()
    out = pd.concat([refs, pd.DataFrame({"fi": fi}), extras, X], axis=1)
    out["grupo_fi"] = out["fi"].map(classificar)
    out["formatos_provaveis"] = out["grupo_fi"].map(
        lambda g: "|".join(grupos[g]) if g in grupos else ""
    )

    colunas = (
        list(refs.columns)
        + ["grupo_fi", "fi", "formatos_provaveis"]
        + list(extras.columns)
        + list(X.columns)
    )
    out = out[colunas]

    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    nomes = list(grupos) + (["indefinido"] if (out["grupo_fi"] == "indefinido").any() else [])
    for grupo in nomes:
        parte = out[out["grupo_fi"] == grupo]
        destino = saida / f"{prefixo}-{grupo}.csv"
        parte.to_csv(destino, index=False)
        print(f"{grupo}: {len(parte)} linhas -> {destino}")
    print(f"total: {len(out)} linhas | FI min {out['fi'].min():.1f} "
          f"mediana {out['fi'].median():.1f} max {out['fi'].max():.1f}")


def main():
    p = argparse.ArgumentParser(description="Separa rostos em grupos pelo indice facial (FI).")
    p.add_argument("--csv", required=True)
    p.add_argument("--saida", default="resultados/fi")
    p.add_argument("--prefixo", default="faces-fi")
    p.add_argument(
        "--fonte-fi",
        choices=["antropometrico", "features", "csv"],
        default="antropometrico",
    )
    p.add_argument("--faixas", type=int, choices=[3, 5], default=3)
    a = p.parse_args()
    executar(a.csv, a.saida, a.prefixo, a.fonte_fi, a.faixas)


if __name__ == "__main__":
    main()
