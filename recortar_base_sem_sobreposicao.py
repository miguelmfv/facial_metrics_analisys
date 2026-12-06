"""Recorta da base filtrada por visagismo as fotos que treinaram o modelo de rosto.

Por que existe
--------------
As previsoes de formato de rosto que entram no classificador de armacao saem de
um modelo ajustado sobre o conjunto A. Parte das fotografias do conjunto de
armacoes e a mesma: 78 das 1.177 linhas da base filtrada. Nessas linhas a
previsao de rosto e feita *dentro* da amostra de treino e e mais confiante do
que jamais sera para uma foto nova, o que favoreceria exatamente as
configuracoes que recebem o formato de rosto na entrada.

`medir_pareado_sem_rosto.py --sem-fotos-do-treino` ja aplica esse controle, mas
so para a entrada `29 features + probabilidades de rosto`. Para medir o mesmo
efeito sobre a **configuracao servida** (one-hot, RF regularizada) e sobre a
**tabela de consulta**, e preciso dar a base recortada ao
`treinar_rf_base_visagismo.py`, que le um CSV ja filtrado. E o que este script
produz.

O criterio de descarte e identico ao do `medir_pareado_sem_rosto.py`: a linha sai
quando o seu `file_name` aparece na base de treino do classificador de rosto. Nas
duas bases o nome do arquivo e derivado do conteudo da imagem, entao a
identificacao e por conteudo, nao por caminho.

Uso::

    python recortar_base_sem_sobreposicao.py
    python treinar_rf_base_visagismo.py \
        --csv resultados/controle-sobreposicao-treino/base-visagismo-sem-imagens-do-treino.csv \
        --saida-dir resultados/controle-sobreposicao-treino/sem-sobreposicao

Para a referencia com as 78 linhas presentes, nos mesmos folds e com a mesma
semente, rode o `treinar_rf_base_visagismo.py` sem `--csv` e aponte
`--saida-dir` para `resultados/controle-sobreposicao-treino/base-completa-referencia`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BASE_FILTRADA = (
    "resultados/test-miguel-1/"
    "teste-miguel-visagismo-rostoEarmacao - review_com_prob_rosto.csv"
)
TREINO_ROSTO = "arquivos_csv/faces-rotulagem-manual.csv"
SAIDA = (
    "resultados/controle-sobreposicao-treino/"
    "base-visagismo-sem-imagens-do-treino.csv"
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=BASE_FILTRADA, help="base filtrada por visagismo")
    ap.add_argument("--sep", default=",")
    ap.add_argument("--group", default="model_id")
    ap.add_argument(
        "--csv-treino-rosto",
        default=TREINO_ROSTO,
        help="base em que o classificador de formato de rosto foi treinado",
    )
    ap.add_argument("--saida", default=SAIDA)
    args = ap.parse_args()

    caminho = Path(args.csv)
    if not caminho.is_file():
        raise SystemExit(f"CSV nao encontrado: {caminho}")
    treino = Path(args.csv_treino_rosto)
    if not treino.is_file():
        raise SystemExit(f"CSV de treino do rosto nao encontrado: {treino}")

    df = pd.read_csv(caminho, sep=args.sep, index_col=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    print(
        f"Base filtrada por visagismo: {len(df)} linhas, "
        f"{df[args.group].astype(str).nunique()} modelos de armacao."
    )

    nomes = set(pd.read_csv(treino)["file_name"].astype(str))
    contaminadas = df["file_name"].astype(str).isin(nomes)
    print(
        f"Descartadas por sobreposicao com {treino}: {int(contaminadas.sum())} linhas. "
        "Nelas a previsao de formato de rosto e feita dentro da amostra de treino."
    )

    fora = df.loc[~contaminadas].reset_index(drop=True)
    print(
        f"Restam: {len(fora)} linhas, "
        f"{fora[args.group].astype(str).nunique()} modelos de armacao."
    )

    destino = Path(args.saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fora.to_csv(destino, sep=args.sep, index=False, encoding="utf-8")
    print(f"Gravado em {destino}")


if __name__ == "__main__":
    main()
