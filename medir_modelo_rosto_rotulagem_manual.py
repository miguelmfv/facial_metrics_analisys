"""Mede o artefato de FORMATO DE ROSTO da rotulagem manual, que nunca foi medido.

Pedido do autor (30/11/2026): ele vai trocar os artefatos servidos em producao,
e `modelos/modelo_formato_rosto_rotulagem_manual.joblib` entra junto sem que
ninguem tenha visto a acuracia dele. O arquivo foi gravado por
`legado/modelo_formato_rosto.py`, que **imprime** as metricas e nao as guarda:
o dicionario salvo tem so `modelo`, `features` e `alvo`. A impressao se perdeu.

Este script NAO retreina nada que va para producao e NAO grava artefato. Ele
reproduz o protocolo daquele script -- `StratifiedKFold` de 10 folds,
embaralhada, seed 42, o mesmo Random Forest -- sobre a mesma base, e acrescenta
o que faltava la:

1. as **linhas de base do acaso medidas nos mesmos folds** (classe majoritaria
   e sorteio por proporcao), e nao so as calculadas das proporcoes;
2. a conferencia de que o artefato no disco **e** o modelo que este protocolo
   produz -- sem isso, medir um modelo ajustado aqui nao diz nada sobre o
   arquivo que vai ser servido.

POR QUE 0,47 DO ARTEFATO ANTIGO NAO E O NUMERO A BATER
------------------------------------------------------

O 0,47 +/- 0,08 foi medido em **outra base**: 4 classes de rotulo de pasta do
scrape (diamante, oval, quadrado, redondo), aproximadamente balanceadas, com
chute na majoritaria perto de 0,25. Aqui sao 5 classes vindas de rotulagem
manual do autor, desbalanceadas, com chute na majoritaria em 0,357. Base
diferente, rotulo de origem diferente, numero de classes diferente e n
diferente. O que se compara entre as duas e a **distancia de cada uma para o
proprio acaso**, nunca os dois numeros crus lado a lado.

Uso (na raiz do repositorio)::

    python medir_modelo_rosto_rotulagem_manual.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vizo_rosto.features_faciais import build  # noqa: E402


def montar_rf(seed: int) -> RandomForestClassifier:
    """O estimador exato de ``legado/modelo_formato_rosto.py``, linha a linha."""
    return RandomForestClassifier(
        500,
        max_depth=10,
        min_samples_leaf=20,
        random_state=seed,
        max_features=0.3,
        class_weight="balanced_subsample",
    )


def referencias_calculadas(y: pd.Series) -> dict[str, float]:
    p = y.value_counts(normalize=True).to_numpy()
    k = len(p)
    return {
        "acuracia_uniforme": float(1 / k),
        "acuracia_por_proporcao": float(np.sum(p**2)),
        "acuracia_classe_majoritaria": float(p[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", default="arquivos_csv/faces-rotulagem-manual.csv")
    ap.add_argument("--alvo", default="rotulo_validado")
    ap.add_argument("--artefato", default="modelos/modelo_formato_rosto_rotulagem_manual.joblib")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida-dir", default="resultados/medicao-artefatos-novos")
    ap.add_argument("--prefixo", default="rosto-rotulagem-manual")
    args = ap.parse_args()

    caminho = Path(args.csv)
    if not caminho.is_file():
        raise SystemExit(f"CSV nao encontrado: {caminho}")

    df, X = build(str(caminho))
    y = df[args.alvo].astype(str)
    print(f"CSV: {caminho}")
    print(f"Linhas: {len(X)}  |  features: {X.shape[1]}  |  classes: {y.nunique()}")
    print("\nDistribuicao do rotulo:")
    print(y.value_counts().to_string())

    # ------------------------------------------------------------------ 1
    # O artefato no disco e este modelo? Sem isso, tudo abaixo mede um
    # modelo que por acaso tem a mesma configuracao, nao o arquivo servido.
    print(f"\n{'=' * 78}\nCONFERENCIA DO ARTEFATO NO DISCO\n{'=' * 78}")
    if args.artefato == "nenhum":
        # Rodadas de CONTROLE (o rotulo antigo `source_type` nas mesmas fotos)
        # nao correspondem a arquivo nenhum do disco. Conferir contra o artefato
        # de 5 classes so produziria um aviso sem sentido.
        print("--artefato nenhum: rodada de controle, nao corresponde a arquivo no disco.")
        iguais = -1
    else:
        pacote = joblib.load(args.artefato)
        estimador_disco = pacote["modelo"]
        print(f"arquivo: {args.artefato}")
        print(f"chaves do pacote: {sorted(pacote)}")
        print(f"alvo gravado: {pacote.get('alvo')!r}  |  alvo medido: {args.alvo!r}")
        print(f"classes do artefato: {list(estimador_disco.classes_)}")
        print(f"classes da base:     {sorted(y.unique())}")

        mesmas_features = list(pacote["features"]) == list(X.columns)
        print(f"features do artefato == features de build(): {mesmas_features}")
        if not mesmas_features:
            raise SystemExit(
                "A lista de features do artefato nao e a que build() produz hoje. Medir "
                "aqui nao diria nada sobre o arquivo servido."
            )

        referencia = montar_rf(args.seed).fit(X, y)
        iguais = int((referencia.predict(X) == estimador_disco.predict(X)).sum())
        print(
            f"previsoes identicas entre o artefato e um RF reajustado com a mesma "
            f"configuracao e seed: {iguais} de {len(X)}"
        )
        if iguais not in (-1, len(X)):
            print(
                "AVISO: o artefato NAO e reproduzivel por este protocolo. As metricas abaixo\n"
                "       descrevem a configuracao, nao necessariamente o arquivo no disco."
            )

    # ------------------------------------------------------------------ 2
    cv = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    particoes = list(cv.split(X, y))
    y_arr = y.to_numpy()

    competidores = {
        "Random Forest (config do artefato)": montar_rf(args.seed),
        "Baseline: classe majoritaria": DummyClassifier(strategy="most_frequent"),
        "Baseline: sorteio por proporcao": DummyClassifier(
            strategy="stratified", random_state=args.seed
        ),
        "Baseline: uniforme": DummyClassifier(strategy="uniform", random_state=args.seed),
    }

    linhas = []
    fora_do_fold: dict[str, np.ndarray] = {}
    for nome, estimador in competidores.items():
        acc, bal, f1m = [], [], []
        previsto_total = np.empty(len(X), dtype=object)
        for treino, teste in particoes:
            ajustado = estimador.fit(X.iloc[treino], y_arr[treino])
            previsto = ajustado.predict(X.iloc[teste])
            previsto_total[teste] = previsto
            acc.append(float(np.mean(previsto == y_arr[teste])))
            bal.append(float(balanced_accuracy_score(y_arr[teste], previsto)))
            f1m.append(float(f1_score(y_arr[teste], previsto, average="macro")))
        fora_do_fold[nome] = previsto_total
        linhas.append(
            {
                "estimador": nome,
                "acuracia": float(np.mean(acc)),
                "acuracia_desvio": float(np.std(acc)),
                "acuracia_balanceada": float(np.mean(bal)),
                "acuracia_balanceada_desvio": float(np.std(bal)),
                "f1_macro": float(np.mean(f1m)),
                "acuracia_por_fold": [round(v, 4) for v in acc],
            }
        )

    tabela = pd.DataFrame(linhas).set_index("estimador")
    print(f"\n{'=' * 78}\nMEDIDO ({args.folds} folds estratificados, seed {args.seed})\n{'=' * 78}")
    print(tabela.drop(columns=["acuracia_por_fold"]).round(4).to_string())
    print("\nAcuracia por fold:")
    for linha in linhas:
        print(f"  {linha['estimador']:38s} {linha['acuracia_por_fold']}")

    print("\nReferencias calculadas das proporcoes (nao medidas):")
    for nome, valor in referencias_calculadas(y).items():
        print(f"  {nome}: {valor:.3f}")

    rf_nome = "Random Forest (config do artefato)"
    maj_nome = "Baseline: classe majoritaria"
    ganho = tabela.loc[rf_nome, "acuracia"] - tabela.loc[maj_nome, "acuracia"]
    ganho_bal = (
        tabela.loc[rf_nome, "acuracia_balanceada"] - tabela.loc[maj_nome, "acuracia_balanceada"]
    )
    print(
        f"\nGanho sobre o chute na classe majoritaria, medido nos mesmos folds:\n"
        f"  acuracia: {ganho:+.4f}  (desvio entre folds do RF: "
        f"{tabela.loc[rf_nome, 'acuracia_desvio']:.4f})\n"
        f"  acuracia balanceada: {ganho_bal:+.4f}"
    )

    rotulos = sorted(y.unique())
    print("\nMatriz de confusao fora do fold (linhas = real, colunas = previsto):")
    matriz = pd.DataFrame(
        confusion_matrix(y_arr, fora_do_fold[rf_nome], labels=rotulos),
        index=rotulos,
        columns=rotulos,
    )
    print(matriz.to_string())
    print("\n" + classification_report(y_arr, fora_do_fold[rf_nome], zero_division=0))

    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)
    tabela.drop(columns=["acuracia_por_fold"]).round(6).to_csv(
        saida_dir / f"{args.prefixo}--metricas.csv", encoding="utf-8"
    )
    matriz.to_csv(saida_dir / f"{args.prefixo}--matriz-confusao.csv", encoding="utf-8")
    pd.DataFrame(
        {
            "relative_path": df["relative_path"],
            "verdadeiro": y_arr,
            "previsto": fora_do_fold[rf_nome],
            "acertou": y_arr == fora_do_fold[rf_nome],
        }
    ).to_csv(saida_dir / f"{args.prefixo}--predicoes-fora-do-fold.csv", index=False)
    (saida_dir / f"{args.prefixo}--resumo.json").write_text(
        json.dumps(
            {
                "artefato": args.artefato,
                "csv": str(caminho),
                "linhas": int(len(X)),
                "features": int(X.shape[1]),
                "classes": rotulos,
                "distribuicao": {k: int(v) for k, v in y.value_counts().items()},
                "folds": int(args.folds),
                "seed": int(args.seed),
                "artefato_reproduzido": None if iguais == -1 else iguais == len(X),
                "medido_em": date.today().isoformat(),
                "sklearn": sklearn.__version__,
                "python": platform.python_version(),
                "medido_nos_mesmos_folds": linhas,
                "referencias_calculadas": referencias_calculadas(y),
                "comparavel_com_o_artefato_de_4_classes": False,
                "por_que_nao": (
                    "base diferente (rotulagem manual do autor contra rotulo de pasta do "
                    "scrape), 5 classes contra 4, desbalanceada contra aproximadamente "
                    "balanceada, e n diferente. So a distancia de cada uma para o proprio "
                    "acaso e comparavel."
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaidas em {saida_dir} com o prefixo '{args.prefixo}--'.")


if __name__ == "__main__":
    main()
