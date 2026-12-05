"""Treina Random Forest para prever o FORMATO DA ARMACAO na base limpa por visagismo.

Pedido do autor (26/11/2026): rodar um treinamento de Random Forest na base que
ele limpou segundo uma tabela de visagismo propria, usando o rotulo **top-1 do
rosto** como entrada no lugar das probabilidades por classe, que ele removeu do
CSV.

A configuracao e a mesma dos testes anteriores, de proposito, para que os
numeros sejam comparaveis ao `test-miguel-1` e ao `test-02`:

- os dois Random Forest de ``legado/comparar_modelos.py::montar_modelos``
  ("sua config" e "mais regularizada"), com ``SimpleImputer(median)`` na frente;
- ``StratifiedGroupKFold`` agrupado por ``model_id``, porque sao ~1,2 mil fotos
  de ~186 modelos de armacao e, sem o agrupamento, fotos do mesmo produto caem
  no treino e no teste e a acuracia sobe por memorizacao do produto;
- as mesmas metricas, incluindo acuracia top-3, que e a que corresponde ao
  produto (o contrato leva um ranking de 3 formatos).

Tres conjuntos de entrada, medidos nos mesmos folds:

``so features``
    as 29 features faciais. E a linha de base honesta: o que a geometria do
    rosto sozinha prediz.
``features + rosto_top1``
    as 29 features mais o formato de rosto previsto, em one-hot. E o conjunto
    que o autor pediu.
``so rosto_top1``
    apenas o one-hot do formato de rosto. Mede **exatamente** o quanto a tabela
    de visagismo injetada na limpeza determina o rotulo da armacao, sem nenhuma
    contribuicao de geometria.

E uma quarta linha que nao e um modelo, e sim a propria tabela:

``Tabela de consulta (rosto_top1 -> armacao mais frequente)``
    aprende no fold de treino qual armacao e a mais frequente para cada formato
    de rosto e responde isso no fold de teste. **Se o Random Forest nao superar
    esta linha, o modelo nao acrescenta nada a uma tabela de consulta de cinco
    linhas**, e esse e o achado a reportar -- nao um defeito do script.

O que este script nao faz: nao julga a tabela de visagismo que o autor aplicou
(ela veio de fonte dele) e nao reabre o teste de associacao. Ele mede o que a
base limpa sustenta, com o agrupamento que o resultado negativo original exigiu.

Uso tipico (na raiz do repositorio)::

    python treinar_rf_base_visagismo.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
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

#: Prefixo das colunas one-hot do formato de rosto. Prefixo explicito porque
#: ``quadrado`` e ``redondo`` sao nome de formato de rosto **e** de armacao.
PREFIXO_ROSTO = "rosto_eh_"

#: Colunas que identificam a foto e nunca entram como feature.
NAO_FEATURES: tuple[str, ...] = (
    "relative_path",
    "file_name",
    "pose_yaw",
    "frame_shape",
    "model_id",
    "rosto_top1",
    "rosto_top2",
)


class TabelaDeConsulta:
    """A tabela de consulta, medida nos mesmos folds que os modelos.

    Aprende, no fold de treino, a distribuicao de formatos de armacao dentro de
    cada formato de rosto, e responde a mais frequente. Nao tem acesso a nenhuma
    feature: le o formato de rosto das colunas one-hot.

    Existe para responder a unica pergunta que importa numa base filtrada por
    uma tabela: o modelo acrescenta algo a ela, ou so a reproduz com passos a
    mais?
    """

    def __init__(self) -> None:
        self.classes_: np.ndarray = np.array([])
        self._por_rosto: dict[str, np.ndarray] = {}
        self._global: np.ndarray = np.array([])

    @staticmethod
    def _rosto(X: pd.DataFrame) -> pd.Series:
        colunas = [c for c in X.columns if c.startswith(PREFIXO_ROSTO)]
        if not colunas:
            raise ValueError(
                "A tabela de consulta precisa das colunas one-hot do rosto "
                f"('{PREFIXO_ROSTO}*') e o conjunto de entrada nao as tem."
            )
        return (
            X[colunas]
            .idxmax(axis=1)
            .str.removeprefix(PREFIXO_ROSTO)
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TabelaDeConsulta":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.array(sorted(y.unique()))
        indice = {classe: i for i, classe in enumerate(self.classes_)}

        contagem_global = np.zeros(len(self.classes_))
        for classe, n in y.value_counts().items():
            contagem_global[indice[str(classe)]] = n
        self._global = contagem_global / contagem_global.sum()

        self._por_rosto = {}
        for rosto, grupo in y.groupby(self._rosto(X)):
            vetor = np.zeros(len(self.classes_))
            for classe, n in grupo.value_counts().items():
                vetor[indice[str(classe)]] = n
            self._por_rosto[str(rosto)] = vetor / vetor.sum()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.vstack(
            [self._por_rosto.get(rosto, self._global) for rosto in self._rosto(X)]
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def montar_estimadores(seed: int) -> dict[str, tuple[Any, bool]]:
    """Os dois Random Forest dos testes anteriores, mais as linhas de base.

    Mesma configuracao de ``legado/comparar_modelos.py::montar_modelos``, para
    que o numero desta rodada seja comparavel ao das anteriores. ``bool`` diz se
    o estimador precisa do one-hot do rosto na entrada.
    """
    imp = ("imp", SimpleImputer(strategy="median"))
    return {
        "Baseline: classe majoritaria": (DummyClassifier(strategy="most_frequent"), False),
        "Baseline: sorteio por proporcao": (
            DummyClassifier(strategy="stratified", random_state=seed),
            False,
        ),
        "Tabela de consulta (rosto_top1 -> armacao mais frequente)": (
            TabelaDeConsulta(),
            True,
        ),
        "Random Forest (sua config)": (
            Pipeline(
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
            False,
        ),
        "Random Forest (mais regularizada)": (
            Pipeline(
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
            False,
        ),
    }


def acuracia_top_k(proba: np.ndarray, classes: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Fracao de linhas em que a classe verdadeira esta entre as ``k`` primeiras."""
    topk = np.argsort(proba, axis=1)[:, -k:]
    rotulos = np.asarray(classes)[topk]
    return float(np.mean([verdade in linha for verdade, linha in zip(y, rotulos)]))


def medir(
    conjuntos: dict[str, pd.DataFrame],
    y: pd.Series,
    grupos: pd.Series,
    folds: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, pd.DataFrame]]:
    """Mede cada estimador em cada conjunto de entrada, nos mesmos folds.

    Returns:
        A tabela impressa, as metricas por (conjunto, estimador) e as predicoes
        fora-do-fold de cada combinacao -- cada linha prevista exatamente uma
        vez, pelo modelo que nao a viu no treino.
    """
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    qualquer = next(iter(conjuntos.values()))
    particoes = list(cv.split(qualquer, y, grupos))
    y_arr = y.to_numpy()

    linhas: list[dict[str, Any]] = []
    metricas: dict[str, dict[str, Any]] = {}
    oof: dict[str, pd.DataFrame] = {}

    for nome_conjunto, X in conjuntos.items():
        tem_rosto = any(c.startswith(PREFIXO_ROSTO) for c in X.columns)
        for nome, (estimador, exige_rosto) in montar_estimadores(seed).items():
            if exige_rosto and not tem_rosto:
                continue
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
                            ajustado.predict_proba(X.iloc[teste]),
                            ajustado.classes_,
                            y_arr[teste],
                        )
                    )
            registro = {
                "acuracia": float(np.mean(acc)),
                "acuracia_desvio": float(np.std(acc)),
                "acuracia_balanceada": float(np.mean(bal)),
                "acuracia_balanceada_desvio": float(np.std(bal)),
                "f1_macro": float(np.mean(f1m)),
                "top3": float(np.mean(top3)) if top3 else float("nan"),
            }
            metricas[f"{nome_conjunto} | {nome}"] = registro
            linhas.append({"conjunto": nome_conjunto, "estimador": nome, **registro})
            oof[f"{nome_conjunto} | {nome}"] = previsto_oof.to_frame("previsto")

    tabela = pd.DataFrame(linhas).set_index(["conjunto", "estimador"])
    return tabela, metricas, oof


def referencias_do_acaso(y: pd.Series) -> dict[str, float]:
    """Os pontos de comparacao que dizem se o modelo aprendeu algo."""
    proporcoes = y.value_counts(normalize=True).to_numpy()
    k = len(proporcoes)
    return {
        "acuracia_uniforme": float(1 / k),
        "acuracia_por_proporcao": float(np.sum(proporcoes**2)),
        "acuracia_classe_majoritaria": float(proporcoes[0]),
        "top3_uniforme": float(min(3, k) / k),
        "top3_ranking_fixo_das_3_mais_frequentes": float(np.sort(proporcoes)[::-1][:3].sum()),
    }


def teto_da_tabela(rosto: pd.Series, y: pd.Series) -> float:
    """Acuracia maxima que o formato de rosto sozinho permite nesta base.

    E a soma, por formato de rosto, da armacao mais frequente dentro dele,
    dividida pelo total. Nenhum modelo que use **apenas** o formato de rosto
    pode passar disso, e um modelo que use as features e chegue perto dele
    provavelmente esta so recuperando o rosto a partir das features.
    """
    cruzada = pd.crosstab(rosto, y)
    return float(cruzada.max(axis=1).sum() / cruzada.to_numpy().sum())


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
    ap.add_argument("--target", default="frame_shape", help="coluna do formato de armacao")
    ap.add_argument("--group", default="model_id", help="coluna do modelo de armacao (grupo da CV)")
    ap.add_argument("--rosto", default="rosto_top1", help="coluna do formato de rosto previsto")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida-dir", default="resultados/test-miguel-2")
    args = ap.parse_args()

    caminho = Path(args.csv)
    if not caminho.is_file():
        raise SystemExit(f"CSV nao encontrado: {caminho}")

    df = pd.read_csv(caminho, sep=args.sep, index_col=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    for coluna in (args.target, args.group, args.rosto):
        if coluna not in df.columns:
            raise SystemExit(
                f"Coluna '{coluna}' nao existe no CSV. Colunas: {list(df.columns)}"
            )

    y = df[args.target].astype(str)
    grupos = df[args.group].astype(str)
    rosto = df[args.rosto].astype(str)

    features = [c for c in df.columns if c not in NAO_FEATURES]
    X_features = df[features].apply(pd.to_numeric, errors="coerce")
    nao_numericas = [c for c in features if X_features[c].isna().all()]
    if nao_numericas:
        raise SystemExit(f"Colunas de feature nao numericas: {nao_numericas}")

    one_hot = pd.get_dummies(rosto, prefix=PREFIXO_ROSTO.rstrip("_"), prefix_sep="_").astype(float)

    print(f"CSV: {caminho}")
    print(
        f"Linhas: {len(df)}  |  features: {X_features.shape[1]}  |  "
        f"modelos de armacao: {grupos.nunique()}  |  classes de armacao: {y.nunique()}"
    )
    print("\nLinhas e modelos distintos por classe de armacao:")
    print(
        pd.DataFrame({"classe": y, "grupo": grupos})
        .groupby("classe")
        .agg(linhas=("grupo", "size"), modelos=("grupo", "nunique"))
        .sort_values("linhas", ascending=False)
        .to_string()
    )
    print(f"\nDistribuicao de {args.rosto}:")
    print(rosto.value_counts().to_string())

    print(f"\n{'=' * 78}\nA TABELA QUE A BASE CARREGA ({args.rosto} x {args.target})\n{'=' * 78}")
    cruzada = pd.crosstab(rosto, y, margins=True, margins_name="total")
    print(cruzada.to_string())
    print(
        "\nCada linha mostra com quais formatos de armacao aquele formato de rosto "
        "sobreviveu a limpeza. E a tabela de visagismo aplicada, lida de volta a "
        "partir dos dados."
    )

    minimo = int(grupos.groupby(y).nunique().min())
    if minimo < args.folds:
        print(
            f"\nAVISO: a classe mais rara tem {minimo} modelos de armacao, menos que os "
            f"{args.folds} folds."
        )
    sobreposicao = int((grupos.groupby(grupos).size() > 0).sum())
    modelos_multi = (
        pd.DataFrame({"grupo": grupos, "classe": y})
        .groupby("grupo")["classe"]
        .nunique()
        .pipe(lambda s: int((s > 1).sum()))
    )
    if modelos_multi:
        print(
            f"AVISO: {modelos_multi} dos {sobreposicao} modelos de armacao aparecem em mais "
            "de uma classe de armacao. O agrupamento por modelo continua valido, mas "
            "esses modelos tem rotulo ambiguo na origem."
        )

    conjuntos = {
        "so features": X_features,
        "features + rosto_top1": pd.concat([X_features, one_hot], axis=1),
        "so rosto_top1": one_hot,
    }

    tabela, metricas, oof = medir(conjuntos, y, grupos, args.folds, args.seed)
    print(f"\n{'=' * 78}\nMEDIDO ({args.folds} folds agrupados por {args.group})\n{'=' * 78}")
    print(tabela.round(3).to_string())

    acaso = referencias_do_acaso(y)
    teto = teto_da_tabela(rosto, y)
    print("\nReferencias do acaso:")
    for nome, valor in acaso.items():
        print(f"  {nome}: {valor:.3f}")
    print(
        f"  teto do formato de rosto sozinho (tabela perfeita nesta base): {teto:.3f}\n"
        "    -- nenhum modelo que use apenas o formato de rosto pode passar disso."
    )

    # O relatorio detalhado sai do melhor Random Forest no conjunto pedido.
    escolhido = max(
        (k for k in metricas if k.startswith("features + rosto_top1 | Random Forest")),
        key=lambda k: metricas[k]["acuracia_balanceada"],
    )
    print(f"\n{'=' * 78}\nDETALHE DE: {escolhido}\n{'=' * 78}")
    previsto = oof[escolhido]["previsto"].to_numpy()
    print("Matriz de confusao (linhas = verdadeiro, colunas = previsto), fora-do-fold:")
    rotulos = sorted(y.unique())
    matriz = pd.DataFrame(
        confusion_matrix(y, previsto, labels=rotulos), index=rotulos, columns=rotulos
    )
    print(matriz.to_string())
    print("\nRelatorio por classe:")
    print(classification_report(y, previsto, labels=rotulos, zero_division=0))

    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)

    tabela.round(5).to_csv(saida_dir / "metricas.csv", encoding="utf-8")
    cruzada.to_csv(saida_dir / "tabela-rosto-x-armacao-na-base-limpa.csv", encoding="utf-8")
    matriz.to_csv(saida_dir / "matriz-confusao.csv", encoding="utf-8")

    # Importancia das features do RF escolhido, reajustado em todas as linhas.
    nome_estimador = escolhido.split(" | ", 1)[1]
    estimador = montar_estimadores(args.seed)[nome_estimador][0]
    X_escolhido = conjuntos["features + rosto_top1"]
    estimador.fit(X_escolhido, y.to_numpy())
    importancias = (
        pd.Series(estimador.named_steps["clf"].feature_importances_, index=X_escolhido.columns)
        .sort_values(ascending=False)
        .rename("importancia")
    )
    importancias.round(5).to_csv(saida_dir / "importancias.csv", encoding="utf-8")
    print("As 12 features mais importantes (modelo reajustado em todas as linhas):")
    print(importancias.head(12).round(4).to_string())
    peso_rosto = float(importancias[importancias.index.str.startswith(PREFIXO_ROSTO)].sum())
    print(f"\nPeso somado das 5 colunas de {args.rosto}: {peso_rosto:.3f} de 1,000")

    predicoes = pd.concat(
        [
            df[[c for c in ("relative_path", "file_name", "model_id") if c in df.columns]],
            y.rename("armacao_verdadeira"),
            rosto.rename("rosto_top1"),
            pd.Series(previsto, index=df.index, name="armacao_prevista"),
        ],
        axis=1,
    )
    predicoes["acertou"] = predicoes["armacao_verdadeira"] == predicoes["armacao_prevista"]
    predicoes.to_csv(saida_dir / "predicoes-fora-do-fold.csv", index=False, encoding="utf-8")

    resumo = {
        "gerado_em": date.today().isoformat(),
        "entrada": {
            "csv": str(caminho),
            "linhas": int(len(df)),
            "modelos_de_armacao": int(grupos.nunique()),
            "classes_de_armacao": sorted(y.unique()),
            "distribuicao_armacao": {str(k): int(v) for k, v in y.value_counts().items()},
            "distribuicao_rosto_top1": {str(k): int(v) for k, v in rosto.value_counts().items()},
            "modelos_em_mais_de_uma_classe": modelos_multi,
        },
        "validacao": {
            "esquema": "StratifiedGroupKFold",
            "folds": int(args.folds),
            "agrupado_por": args.group,
            "seed": int(args.seed),
        },
        "metricas": metricas,
        "referencias_do_acaso": acaso,
        "teto_do_rosto_sozinho": teto,
        "estimador_detalhado": escolhido,
        "peso_das_colunas_de_rosto": peso_rosto,
        "ambiente": {"sklearn": sklearn.__version__, "python": platform.python_version()},
        "ressalva": (
            "A base foi limpa por uma tabela de visagismo, entao o rotulo da armacao "
            "ja e, em parte, funcao do formato de rosto. Comparar o Random Forest com "
            "a linha 'Tabela de consulta' e com o teto do rosto sozinho e o que separa "
            "aprendizado de reproducao da tabela injetada. Nenhuma metrica desta "
            "rodada e comparavel com as medidas na base completa."
        ),
    }
    (saida_dir / "resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nSaidas em {saida_dir}:")
    for nome in (
        "metricas.csv",
        "tabela-rosto-x-armacao-na-base-limpa.csv",
        "matriz-confusao.csv",
        "importancias.csv",
        "predicoes-fora-do-fold.csv",
        "resumo.json",
    ):
        print(f"  {saida_dir / nome}")


if __name__ == "__main__":
    main()
