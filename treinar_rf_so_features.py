"""Random Forest para prever o FORMATO DA ARMACAO **sem** o formato de rosto na entrada.

Pedido do autor (29/11/2026): rodar o Random Forest na base de armacoes usando
**somente** as classes de armacao e as features calculadas -- nenhuma coluna de
formato de rosto, nem o rotulo top-1, nem as probabilidades.

Por que esta rodada existe e nao e redundante com o `test-miguel-2`
---------------------------------------------------------------------

No `test-miguel-2` o conjunto "so features" apareceu como linha de uma tabela
maior e marcou 0,426 de acuracia na base limpa -- bem acima do chute (0,295).
Aquilo levanta uma duvida que **so esta rodada responde**: o desempenho vem da
geometria facial, ou vem de a limpeza por visagismo ter tornado o rotulo da
armacao uma funcao do formato de rosto, que as features recuperam sozinhas?

A resposta sai do contraste entre as duas bases, com o **mesmo** estimador, a
mesma validacao e **nenhuma** coluna de rosto em nenhuma das duas:

- se a base limpa marcar muito mais que a completa, o ganho e da **filtragem**,
  nao das medidas do rosto. As features estao recuperando o formato de rosto e,
  por ele, o rotulo que a limpeza deixou passar;
- se as duas marcarem parecido, o sinal e geometrico de verdade.

Por isso o script roda com `--csv` e deve ser executado nas duas bases, no mesmo
diretorio de saida, com prefixos diferentes.

A validacao e a de sempre, e nao e detalhe: ``StratifiedGroupKFold`` agrupado
por ``model_id``. Sem isso, fotos do mesmo modelo de armacao caem no treino e no
teste e a acuracia sobe por memorizacao do produto.

Uso (na raiz do repositorio)::

    # base limpa por visagismo (1177 linhas)
    python treinar_rf_so_features.py --prefixo base-limpa

    # base completa, mesmas 5 classes de armacao (2550 linhas)
    python treinar_rf_so_features.py \
        --csv "resultados/test-miguel-1/review_com_prob_rosto.csv" --sep ";" \
        --prefixo base-completa
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

#: Colunas que NAO sao feature. As tres ultimas sao o ponto desta rodada: toda
#: coluna de formato de rosto fica fora, por nome e por prefixo.
NAO_FEATURES: tuple[str, ...] = (
    "relative_path",
    "file_name",
    "pose_yaw",
    "frame_shape",
    "source_type",
    "model_id",
    "frame_id",
    "rosto_top1",
    "rosto_top2",
)

#: Prefixos de coluna que tambem ficam fora. Checado em tempo de execucao e
#: impresso, para que a ausencia do rosto seja **verificada**, nao prometida.
PREFIXOS_PROIBIDOS: tuple[str, ...] = ("p_rosto_", "rosto_eh_", "rosto_")


def montar_estimadores(seed: int) -> dict[str, Any]:
    """Os dois Random Forest de ``legado/comparar_modelos.py``, sem alterar nada."""
    imp = ("imp", SimpleImputer(strategy="median"))
    return {
        "Baseline: classe majoritaria": DummyClassifier(strategy="most_frequent"),
        "Baseline: sorteio por proporcao": DummyClassifier(strategy="stratified", random_state=seed),
        "Random Forest (sua config)": Pipeline(
            [
                imp,
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=3,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest (mais regularizada)": Pipeline(
            [
                imp,
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=6,
                        min_samples_leaf=20,
                        max_features=0.3,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def acuracia_top_k(proba: np.ndarray, classes: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Fracao de linhas em que a classe verdadeira esta entre as ``k`` primeiras."""
    topk = np.argsort(proba, axis=1)[:, -k:]
    rotulos = np.asarray(classes)[topk]
    return float(np.mean([verdade in linha for verdade, linha in zip(y, rotulos)]))


def medir(
    X: pd.DataFrame,
    y: pd.Series,
    grupos: pd.Series,
    folds: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]], dict[str, pd.Series]]:
    """Mede cada estimador nos mesmos folds agrupados, e guarda as predicoes."""
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    particoes = list(cv.split(X, y, grupos))
    y_arr = y.to_numpy()

    linhas: list[dict[str, Any]] = []
    metricas: dict[str, dict[str, float]] = {}
    oof: dict[str, pd.Series] = {}

    for nome, estimador in montar_estimadores(seed).items():
        acc, bal, f1m, top3 = [], [], [], []
        previsto_oof = pd.Series(index=X.index, dtype=object)
        for treino, teste in particoes:
            ajustado = estimador.fit(X.iloc[treino], y_arr[treino])
            previsto = ajustado.predict(X.iloc[teste])
            previsto_oof.iloc[teste] = previsto
            acc.append(float(np.mean(previsto == y_arr[teste])))
            bal.append(float(balanced_accuracy_score(y_arr[teste], previsto)))
            f1m.append(float(f1_score(y_arr[teste], previsto, average="macro")))
            if hasattr(ajustado, "predict_proba") and not nome.startswith("Baseline"):
                top3.append(
                    acuracia_top_k(
                        ajustado.predict_proba(X.iloc[teste]), ajustado.classes_, y_arr[teste]
                    )
                )
        registro = {
            "acuracia": float(np.mean(acc)),
            "acuracia_desvio": float(np.std(acc)),
            "acuracia_balanceada": float(np.mean(bal)),
            "acuracia_balanceada_desvio": float(np.std(bal)),
            "f1_macro": float(np.mean(f1m)),
            "top3": float(np.mean(top3)) if top3 else float("nan"),
            "top3_desvio": float(np.std(top3)) if top3 else float("nan"),
        }
        metricas[nome] = registro
        linhas.append({"estimador": nome, **registro})
        oof[nome] = previsto_oof

    return pd.DataFrame(linhas).set_index("estimador"), metricas, oof


def referencias_do_acaso(y: pd.Series) -> dict[str, float]:
    proporcoes = y.value_counts(normalize=True).to_numpy()
    k = len(proporcoes)
    return {
        "acuracia_uniforme": float(1 / k),
        "acuracia_por_proporcao": float(np.sum(proporcoes**2)),
        "acuracia_classe_majoritaria": float(proporcoes[0]),
        "top3_uniforme": float(min(3, k) / k),
        "top3_ranking_fixo_das_3_mais_frequentes": float(np.sort(proporcoes)[::-1][:3].sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--csv",
        default=(
            "resultados/test-miguel-1/"
            "teste-miguel-visagismo-rostoEarmacao - review_com_prob_rosto.csv"
        ),
    )
    ap.add_argument("--sep", default=",")
    ap.add_argument("--target", default=None, help="default: frame_shape, ou source_type")
    ap.add_argument("--group", default=None, help="default: model_id, ou frame_id")
    ap.add_argument("--excluir", nargs="*", default=[], help="classes de armacao a descartar")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefixo", default="base", help="prefixo dos arquivos de saida")
    ap.add_argument("--saida-dir", default="resultados/test-miguel-3")
    args = ap.parse_args()

    caminho = Path(args.csv)
    if not caminho.is_file():
        raise SystemExit(f"CSV nao encontrado: {caminho}")
    df = pd.read_csv(caminho, sep=args.sep, index_col=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    target = args.target or ("frame_shape" if "frame_shape" in df.columns else "source_type")
    group = args.group or ("model_id" if "model_id" in df.columns else "frame_id")
    for coluna in (target, group):
        if coluna not in df.columns:
            raise SystemExit(f"Coluna '{coluna}' nao existe. Colunas: {list(df.columns)[:15]}...")

    if args.excluir:
        antes = len(df)
        df = df[~df[target].astype(str).isin(args.excluir)].reset_index(drop=True)
        print(f"Classes excluidas {args.excluir}: {antes - len(df)} linhas removidas.")

    y = df[target].astype(str)
    grupos = df[group].astype(str)

    # A entrada: so as features. Toda coluna de rosto fica fora, e isso e
    # conferido e impresso -- a promessa de "sem o formato de rosto" nao vale
    # nada se nao for verificada a cada rodada.
    descartadas_por_nome = [c for c in df.columns if c in NAO_FEATURES]
    descartadas_por_prefixo = [
        c
        for c in df.columns
        if c not in NAO_FEATURES and c.startswith(PREFIXOS_PROIBIDOS)
    ]
    features = [
        c
        for c in df.columns
        if c not in NAO_FEATURES and not c.startswith(PREFIXOS_PROIBIDOS)
    ]
    X = df[features].apply(pd.to_numeric, errors="coerce")
    nao_numericas = [c for c in features if X[c].isna().all()]
    if nao_numericas:
        raise SystemExit(f"Colunas de feature nao numericas: {nao_numericas}")

    print(f"CSV: {caminho}")
    print(f"Alvo: {target}  |  grupo da CV: {group}")
    print(f"Linhas: {len(df)}  |  modelos de armacao: {grupos.nunique()}  |  classes: {y.nunique()}")
    print(f"\nFeatures usadas ({X.shape[1]}): {list(X.columns)}")
    print(f"Fora por nome: {descartadas_por_nome}")
    print(f"Fora por serem de ROSTO: {descartadas_por_prefixo or 'nenhuma coluna de rosto no CSV'}")
    sobrou_rosto = [c for c in X.columns if "rosto" in c.lower()]
    if sobrou_rosto:
        raise SystemExit(f"Sobrou coluna de rosto na entrada: {sobrou_rosto}")
    print("Conferido: nenhuma coluna de formato de rosto na entrada.")

    print("\nLinhas e modelos distintos por classe de armacao:")
    print(
        pd.DataFrame({"classe": y, "grupo": grupos})
        .groupby("classe")
        .agg(linhas=("grupo", "size"), modelos=("grupo", "nunique"))
        .sort_values("linhas", ascending=False)
        .to_string()
    )
    minimo = int(grupos.groupby(y).nunique().min())
    if minimo < args.folds:
        print(f"AVISO: a classe mais rara tem {minimo} modelos, menos que os {args.folds} folds.")
    ambiguos = (
        pd.DataFrame({"grupo": grupos, "classe": y})
        .groupby("grupo")["classe"]
        .nunique()
        .pipe(lambda s: int((s > 1).sum()))
    )
    if ambiguos:
        print(f"AVISO: {ambiguos} modelos de armacao aparecem em mais de uma classe.")

    tabela, metricas, oof = medir(X, y, grupos, args.folds, args.seed)
    print(f"\n{'=' * 78}\nMEDIDO ({args.folds} folds agrupados por {group}) -- SO FEATURES\n{'=' * 78}")
    print(tabela.round(3).to_string())

    acaso = referencias_do_acaso(y)
    print("\nReferencias do acaso:")
    for nome, valor in acaso.items():
        print(f"  {nome}: {valor:.3f}")

    melhor = max(
        (n for n in metricas if n.startswith("Random Forest")),
        key=lambda n: metricas[n]["acuracia_balanceada"],
    )
    print(f"\n{'=' * 78}\nDETALHE DE: {melhor}\n{'=' * 78}")
    previsto = oof[melhor].to_numpy()
    rotulos = sorted(y.unique())
    matriz = pd.DataFrame(
        confusion_matrix(y, previsto, labels=rotulos), index=rotulos, columns=rotulos
    )
    print("Matriz de confusao fora-do-fold (linhas = verdadeiro, colunas = previsto):")
    print(matriz.to_string())
    print("\nRelatorio por classe:")
    print(classification_report(y, previsto, labels=rotulos, zero_division=0))

    estimador = montar_estimadores(args.seed)[melhor]
    estimador.fit(X, y.to_numpy())
    importancias = (
        pd.Series(estimador.named_steps["clf"].feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .rename("importancia")
    )
    print("As 10 features mais importantes (modelo reajustado em todas as linhas):")
    print(importancias.head(10).round(4).to_string())

    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)
    p = args.prefixo
    tabela.round(5).to_csv(saida_dir / f"{p}--metricas.csv", encoding="utf-8")
    matriz.to_csv(saida_dir / f"{p}--matriz-confusao.csv", encoding="utf-8")
    importancias.round(5).to_csv(saida_dir / f"{p}--importancias.csv", encoding="utf-8")
    predicoes = pd.concat(
        [
            df[[c for c in ("relative_path", "file_name", group) if c in df.columns]],
            y.rename("armacao_verdadeira"),
            pd.Series(previsto, index=df.index, name="armacao_prevista"),
        ],
        axis=1,
    )
    predicoes["acertou"] = predicoes["armacao_verdadeira"] == predicoes["armacao_prevista"]
    predicoes.to_csv(saida_dir / f"{p}--predicoes-fora-do-fold.csv", index=False, encoding="utf-8")

    resumo = {
        "gerado_em": date.today().isoformat(),
        "pergunta": (
            "Quanto o formato da armacao e previsivel a partir SO das features faciais, "
            "sem nenhuma coluna de formato de rosto na entrada?"
        ),
        "entrada": {
            "csv": str(caminho),
            "linhas": int(len(df)),
            "modelos_de_armacao": int(grupos.nunique()),
            "classes": rotulos,
            "distribuicao": {str(k): int(v) for k, v in y.value_counts().items()},
            "n_features": int(X.shape[1]),
            "features": list(X.columns),
            "colunas_de_rosto_descartadas": descartadas_por_prefixo,
            "modelos_em_mais_de_uma_classe": ambiguos,
        },
        "validacao": {
            "esquema": "StratifiedGroupKFold",
            "folds": int(args.folds),
            "agrupado_por": group,
            "seed": int(args.seed),
        },
        "metricas": metricas,
        "referencias_do_acaso": acaso,
        "melhor_random_forest": melhor,
        "ambiente": {"sklearn": sklearn.__version__, "python": platform.python_version()},
    }
    (saida_dir / f"{p}--resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaidas em {saida_dir} com o prefixo '{p}'.")


if __name__ == "__main__":
    main()
