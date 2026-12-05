"""Versiona o classificador de FORMATO DE ARMACAO treinado na base limpa por visagismo.

Pedido do autor (29/11/2026): a partir do que o `test-miguel-2` mediu, gerar o
``.joblib`` do classificador de armacao para ele ajustar o backend e o pipeline
de producao.

A diferenca em relacao a ``treinar_modelo_armacao.py``, que gerou o artefato em
producao hoje, e a **base**: ali eram as 2832 fotos com o rotulo da pasta do
scrape; aqui sao as 1177 linhas que sobraram depois da limpeza por uma tabela
de visagismo de fonte do autor, com 5 classes de armacao (sem ``coracao`` e sem
``gatinho``).

O PROBLEMA DE COMPATIBILIDADE QUE ESTE SCRIPT RESOLVE
-----------------------------------------------------

O ``test-miguel-2`` usou como entrada o **one-hot do rotulo top-1 do rosto**,
porque era o que estava no CSV do autor. O pipeline de producao nao sabe montar
isso: ``modelo_armacao._montar_linha`` preenche as colunas ``p_rosto_*`` com as
**probabilidades** que saem do classificador de rosto -- numeros moles, maximo
medido 0,70 nesta base. Versionar o modelo treinado em one-hot e servi-lo com
probabilidades moles e um descasamento treino/producao **silencioso**: carrega,
roda, e responde pior do que foi medido, sem erro nenhum.

Por isso este script mede os dois na **mesma** particao:

``features+probs_rosto``
    as 29 features mais as 5 probabilidades de rosto. **E o que o pacote
    `vizo_rosto` ja serve hoje, sem mudar uma linha de codigo.**
``features+rosto_onehot``
    as 29 features mais o one-hot do top-1, exatamente como no
    ``test-miguel-2``. Exige mudanca no pacote para ser servido sem
    descasamento.

A regra de escolha esta declarada em :func:`escolher`: vence o top-3 (a metrica
do produto, que leva um ranking de 3 formatos), **mas** o conjunto compativel
leva a vaga se estiver a menos de um desvio-padrao do melhor. Trocar o contrato
do pacote por um ganho dentro do ruido nao se paga.

O QUE O ARTEFATO CARREGA DENTRO, DE PROPOSITO
---------------------------------------------

As metricas de **todos** os conjuntos e estimadores medidos, as referencias do
acaso, e a linha que mais importa aqui: a **tabela de consulta** de 5 linhas
(formato de rosto -> armacao mais frequente), que no ``test-miguel-2`` ganhou do
Random Forest em acerto bruto e em top-3. Quem carregar o artefato le isso sem
ir atras de documento nenhum.

Uso (na raiz do repositorio)::

    python treinar_modelo_armacao_base_limpa.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vizo_rosto import carregar  # noqa: E402
from vizo_rosto.modelo_armacao import PREFIXO_PROB_ROSTO, carregar_armacao  # noqa: E402

#: Prefixo das colunas one-hot. Deliberadamente **diferente** de
#: ``PREFIXO_PROB_ROSTO``: se as colunas one-hot se chamassem ``p_rosto_*``, o
#: pacote carregaria o artefato e serviria probabilidades moles no lugar do
#: one-hot sem reclamar. O nome diferente transforma um erro silencioso em uma
#: recusa na carga.
PREFIXO_ONEHOT = "rosto_eh_"

#: Nome do conjunto de entrada one-hot. **Nao** esta em
#: ``modelo_armacao.CONJUNTOS_ENTRADA``, e e por isso que um artefato gravado
#: com ele e recusado na carga pelo pacote atual -- de proposito.
CONJUNTO_ONEHOT = "features+rosto_onehot"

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
    """A tabela de 5 linhas, medida nos mesmos folds (ver ``test-miguel-2``).

    Nao e candidata a ser versionada: existe para que o artefato guarde o
    numero que ela faz, que e o que diz se o modelo acrescenta algo a ela.
    """

    def __init__(self, rosto: pd.Series) -> None:
        self._rosto_completo = rosto.astype(str)
        self.classes_: np.ndarray = np.array([])
        self._por_rosto: dict[str, np.ndarray] = {}
        self._global: np.ndarray = np.array([])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TabelaDeConsulta":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.array(sorted(y.unique()))
        indice = {classe: i for i, classe in enumerate(self.classes_)}
        global_ = np.zeros(len(self.classes_))
        for classe, n in y.value_counts().items():
            global_[indice[str(classe)]] = n
        self._global = global_ / global_.sum()
        self._por_rosto = {}
        for rosto, grupo in y.groupby(self._rosto_completo.loc[X.index]):
            vetor = np.zeros(len(self.classes_))
            for classe, n in grupo.value_counts().items():
                vetor[indice[str(classe)]] = n
            self._por_rosto[str(rosto)] = vetor / vetor.sum()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.vstack(
            [
                self._por_rosto.get(rosto, self._global)
                for rosto in self._rosto_completo.loc[X.index]
            ]
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def montar_candidatos(seed: int) -> dict[str, tuple[Any, bool]]:
    """Os dois Random Forest de ``legado/comparar_modelos.py``, sem mudar nada.

    O booleano diz se o estimador e candidato a ser **versionado**. As linhas de
    base entram na medicao e nao na vaga.
    """
    imp = ("imp", SimpleImputer(strategy="median"))
    return {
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
            True,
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
            True,
        ),
    }


def montar_referencias(seed: int, rosto: pd.Series) -> dict[str, Any]:
    """As linhas que nao concorrem a vaga, mas entram no artefato."""
    return {
        "Baseline: classe majoritaria": DummyClassifier(strategy="most_frequent"),
        "Baseline: sorteio por proporcao": DummyClassifier(strategy="stratified", random_state=seed),
        "Tabela de consulta (rosto -> armacao mais frequente)": TabelaDeConsulta(rosto),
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
    rosto: pd.Series,
    folds: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Mede tudo nos MESMOS folds, agrupados por modelo de armacao."""
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    qualquer = next(iter(conjuntos.values()))
    particoes = list(cv.split(qualquer, y, grupos))
    y_arr = y.to_numpy()

    linhas: list[dict[str, Any]] = []
    metricas: dict[str, dict[str, float]] = {}

    for nome_conjunto, X in conjuntos.items():
        estimadores: dict[str, Any] = {
            nome: est for nome, (est, _) in montar_candidatos(seed).items()
        }
        estimadores.update(montar_referencias(seed, rosto))
        for nome, estimador in estimadores.items():
            acc, bal, f1m, top3 = [], [], [], []
            for treino, teste in particoes:
                ajustado = estimador.fit(X.iloc[treino], y_arr[treino])
                previsto = ajustado.predict(X.iloc[teste])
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
                "top3_desvio": float(np.std(top3)) if top3 else float("nan"),
            }
            metricas[f"{nome_conjunto} | {nome}"] = registro
            linhas.append({"conjunto": nome_conjunto, "estimador": nome, **registro})

    return pd.DataFrame(linhas).set_index(["conjunto", "estimador"]), metricas


def escolher(metricas: dict[str, dict[str, float]], compativel: str) -> tuple[str, str]:
    """Escolhe o que vai ser versionado, e devolve tambem o porque.

    Regra, declarada: vence o **top-3**, que e a metrica do produto. Mas o
    conjunto compativel com o pipeline atual leva a vaga se estiver a menos de
    um desvio-padrao do melhor -- mudar o contrato do pacote por ganho dentro
    do ruido nao se paga.
    """
    candidatos = {
        chave: m
        for chave, m in metricas.items()
        if " | Random Forest" in chave and not np.isnan(m["top3"])
    }
    melhor = max(candidatos, key=lambda c: candidatos[c]["top3"])
    if melhor.startswith(compativel):
        return melhor, "melhor top-3 medido, e ja compativel com o pipeline atual"

    melhor_compativel = max(
        (c for c in candidatos if c.startswith(compativel)),
        key=lambda c: candidatos[c]["top3"],
        default=None,
    )
    if melhor_compativel is None:
        return melhor, "nao havia candidato no conjunto compativel"

    diferenca = candidatos[melhor]["top3"] - candidatos[melhor_compativel]["top3"]
    desvio = candidatos[melhor]["top3_desvio"]
    if diferenca < desvio:
        return (
            melhor_compativel,
            f"o melhor top-3 foi '{melhor}', com vantagem de {diferenca:.3f} -- menor "
            f"que o desvio entre folds ({desvio:.3f}). Fica o conjunto compativel com o "
            "pipeline, que nao exige mudanca no pacote",
        )
    return (
        melhor,
        f"vantagem de {diferenca:.3f} em top-3 sobre o melhor compativel, acima do "
        f"desvio entre folds ({desvio:.3f}). EXIGE mudanca no pacote antes de servir",
    )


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
    ap.add_argument("--target", default="frame_shape")
    ap.add_argument("--group", default="model_id")
    ap.add_argument("--rosto", default="rosto_top1")
    ap.add_argument("--modelo-rosto", default="modelos/modelo_formato_rosto_rotulagem_manual.joblib")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", default=None, help="default: derivado do conjunto escolhido")
    ap.add_argument("--saida-dir", default="resultados/test-miguel-2")
    ap.add_argument(
        "--conjunto",
        default="auto",
        choices=["auto", "features+probs_rosto", CONJUNTO_ONEHOT],
        help="'auto' aplica a regra de escolher(); os outros forcam o conjunto de entrada, "
        "o que serve para gravar o artefato COMPATIVEL com o pipeline atual mesmo quando "
        "o one-hot mede um pouco melhor",
    )
    args = ap.parse_args()

    caminho = Path(args.csv)
    if not caminho.is_file():
        raise SystemExit(f"CSV nao encontrado: {caminho}")
    df = pd.read_csv(caminho, sep=args.sep, index_col=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    y = df[args.target].astype(str)
    grupos = df[args.group].astype(str)
    rosto_csv = df[args.rosto].astype(str)
    features = [c for c in df.columns if c not in NAO_FEATURES]
    X_features = df[features].apply(pd.to_numeric, errors="coerce")

    print(f"CSV: {caminho}")
    print(
        f"Linhas: {len(df)}  |  features: {X_features.shape[1]}  |  modelos de armacao: "
        f"{grupos.nunique()}  |  classes de armacao: {y.nunique()}"
    )

    # As probabilidades de rosto, recalculadas com o MESMO modelo que gerou o
    # rosto_top1 do CSV. Sao elas que o pipeline de producao entrega.
    modelo_rosto = carregar(args.modelo_rosto, classes_esperadas=None)
    proba = modelo_rosto.estimador.predict_proba(X_features.fillna(X_features.median()))
    classes_rosto = list(modelo_rosto.classes)
    P = pd.DataFrame(
        proba,
        columns=[f"{PREFIXO_PROB_ROSTO}{c}" for c in classes_rosto],
        index=df.index,
    )
    print(f"Modelo de rosto: {Path(args.modelo_rosto).name}  |  classes: {classes_rosto}")

    # Integridade: o argmax das probabilidades tem de ser o rosto_top1 do CSV.
    # Se divergir, o CSV limpo nao veio deste modelo e nada abaixo vale.
    top1_recalculado = pd.Series(
        [classes_rosto[i] for i in np.argmax(proba, axis=1)], index=df.index
    )
    divergentes = int((top1_recalculado != rosto_csv).sum())
    print(
        f"Conferencia: argmax das probabilidades == '{args.rosto}' do CSV em "
        f"{len(df) - divergentes} de {len(df)} linhas."
    )
    if divergentes:
        raise SystemExit(
            f"{divergentes} linhas divergem. O CSV limpo nao foi produzido por "
            f"'{args.modelo_rosto}', e treinar com estas probabilidades seria treinar "
            "com uma entrada que nao e a que gerou o rotulo. Confira o modelo."
        )

    onehot = pd.get_dummies(rosto_csv, prefix=PREFIXO_ONEHOT.rstrip("_"), prefix_sep="_").astype(
        float
    )
    # Garante uma coluna por classe do modelo de rosto, mesmo que alguma nao
    # apareca nesta base: senao o artefato pede uma coluna que a producao nao
    # monta (ou o contrario) quando o rosto previsto for a classe ausente.
    for classe in classes_rosto:
        coluna = f"{PREFIXO_ONEHOT}{classe}"
        if coluna not in onehot.columns:
            onehot[coluna] = 0.0
            print(f"Aviso: nenhuma linha com rosto '{classe}'; coluna {coluna} entra zerada.")
    onehot = onehot[[f"{PREFIXO_ONEHOT}{c}" for c in classes_rosto]]

    compativel = "features+probs_rosto"
    conjuntos = {
        compativel: pd.concat([X_features, P], axis=1),
        CONJUNTO_ONEHOT: pd.concat([X_features, onehot], axis=1),
        "features": X_features,
        "probs_rosto": P,
    }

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
        print(f"\nAVISO: a classe mais rara tem {minimo} modelos, menos que os {args.folds} folds.")

    tabela, metricas = medir(conjuntos, y, grupos, rosto_csv, args.folds, args.seed)
    print(f"\n{'=' * 78}\nMEDIDO ({args.folds} folds agrupados por {args.group})\n{'=' * 78}")
    print(tabela.round(3).to_string())

    acaso = referencias_do_acaso(y)
    print("\nReferencias do acaso:")
    for nome, valor in acaso.items():
        print(f"  {nome}: {valor:.3f}")

    escolhido, porque = escolher(metricas, compativel)
    if args.conjunto != "auto":
        forcado = max(
            (c for c in metricas if c.startswith(args.conjunto) and " | Random Forest" in c),
            key=lambda c: metricas[c]["top3"],
        )
        if forcado != escolhido:
            porque = (
                f"conjunto forcado por --conjunto={args.conjunto}. A regra automatica teria "
                f"escolhido '{escolhido}' ({porque})"
            )
        escolhido = forcado
    nome_conjunto, nome_estimador = escolhido.split(" | ", 1)
    print(f"\n{'=' * 78}\nESCOLHIDO: {escolhido}\n{'=' * 78}")
    print(f"Motivo: {porque}")

    tabela_consulta = metricas.get(
        f"{nome_conjunto} | Tabela de consulta (rosto -> armacao mais frequente)"
    )
    if tabela_consulta:
        m = metricas[escolhido]
        print(
            f"\nContra a tabela de consulta de 5 linhas no mesmo conjunto: "
            f"acuracia {m['acuracia']:.3f} contra {tabela_consulta['acuracia']:.3f}, "
            f"top-3 {m['top3']:.3f} contra {tabela_consulta['top3']:.3f}."
        )
        if m["top3"] <= tabela_consulta["top3"]:
            print(
                "ATENCAO: o top-3 do modelo NAO supera o da tabela de consulta. O artefato\n"
                "         reproduz a regra injetada na limpeza; ele nao acrescenta acerto a\n"
                "         uma tabela de cinco linhas. Isso nao impede o uso, e e o achado\n"
                "         que tem de viajar com a recomendacao."
            )

    estimador = montar_candidatos(args.seed)[nome_estimador][0]
    X_final = conjuntos[nome_conjunto]
    estimador.fit(X_final, y.to_numpy())

    # ATENCAO AO FORMATO DE `metricas`. O pacote le as metricas do artefato por
    # ``metricas[procedencia['modelo_escolhido']]`` -- chave de ESTIMADOR, sem o
    # nome do conjunto (``modelo_armacao.metricas_do_escolhido``). Se o
    # dicionario vier com as chaves "conjunto | estimador" que a medicao usa, a
    # busca falha em silencio, ``metricas_do_escolhido`` devolve ``{}`` e
    # ``recomendacao.montar_aviso`` monta o aviso **sem as frases de acuracia**.
    # Ou seja: o texto que chega ao usuario perde os numeros e ninguem reclama.
    # Por isso `metricas` sai no formato que o pacote espera, e a tabela
    # completa viaja ao lado, em `metricas_todos_os_conjuntos`.
    metricas_do_conjunto = {
        chave.split(" | ", 1)[1]: valor
        for chave, valor in metricas.items()
        if chave.startswith(f"{nome_conjunto} | ")
    }

    pacote = {
        "modelo": estimador,
        "features": list(X_final.columns),
        "alvo": args.target,
        "conjunto_entrada": nome_conjunto,
        "classes": [str(c) for c in estimador.classes_],
        "metricas": metricas_do_conjunto,
        "metricas_todos_os_conjuntos": metricas,
        "metrica_de_selecao": "top3",
        "modelo_escolhido": nome_estimador,
        "motivo_da_escolha": porque,
        "referencias_do_acaso": acaso,
        "procedencia": {
            # Repetido aqui de proposito: e DAQUI que metricas_do_escolhido le.
            "modelo_escolhido": nome_estimador,
            "csv": str(caminho),
            "base": (
                "1177 linhas da base de armacoes limpas pelo autor com uma tabela de "
                "visagismo de fonte propria; 5 classes de armacao (sem coracao e sem "
                "gatinho). Ver resultados/test-miguel-2/README.md."
            ),
            "linhas": int(len(df)),
            "grupos": int(grupos.nunique()),
            "modelo_rosto": str(Path(args.modelo_rosto).name),
            "classes_de_rosto": classes_rosto,
            "folds": int(args.folds),
            "seed": int(args.seed),
            "treinado_em": date.today().isoformat(),
            "sklearn": sklearn.__version__,
            "python": platform.python_version(),
            "decisoes": ["D-79", "D-80", "D-81"],
        },
        "ressalva": (
            "Treinado em base filtrada por uma tabela de visagismo. O rotulo da armacao "
            "e, em parte, funcao do formato de rosto previsto, e nenhuma metrica deste "
            "artefato e comparavel com as medidas na base completa (acuracia 0,27 contra "
            "baseline 0,269). A pergunta que ele responde e 'o modelo reproduz a tabela?', "
            "nao 'as pessoas usam a armacao que o visagismo recomenda?'. O p = 0,176 do "
            "teste de permutacao segue valido e nao e refutado por nada aqui."
        ),
    }

    sufixo = "_onehot" if nome_conjunto == CONJUNTO_ONEHOT else ""
    saida = Path(
        args.saida or f"modelos/modelo_formato_armacao_base_limpa{sufixo}.joblib"
    )
    saida.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pacote, saida)
    print(f"\nArtefato salvo em: {saida}")

    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)
    tabela.round(5).to_csv(saida_dir / "metricas-artefato-base-limpa.csv", encoding="utf-8")
    (saida_dir / f"procedencia-artefato-base-limpa{sufixo}.json").write_text(
        json.dumps(
            {
                "arquivo": str(saida),
                "escolhido": escolhido,
                "motivo": porque,
                "procedencia": pacote["procedencia"],
                "metricas_do_escolhido": metricas[escolhido],
                "ressalva": pacote["ressalva"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Prova de carga pelo pacote, no caminho exato da producao.
    print(f"\n{'=' * 78}\nPROVA DE CARGA E DE INFERENCIA\n{'=' * 78}")
    carregado = None
    for rotulo, kwargs in (
        ("com as classes esperadas default", {}),
        ("com classes_esperadas=None", {"classes_esperadas": None}),
    ):
        try:
            carregado = carregar_armacao(saida, **kwargs)
            print(f"carregar_armacao() {rotulo}: OK")
            break
        except Exception as erro:
            print(f"carregar_armacao() {rotulo} RECUSOU:\n  {type(erro).__name__}: {erro}")

    linha = X_features.iloc[0]
    feats = {str(k): float(v) for k, v in linha.items()}
    previsao_rosto = modelo_rosto.prever(feats)
    print("\nUma medicao da propria base:")
    print(f"  rosto previsto: {previsao_rosto.formato}  |  armacao real: {y.iloc[0]}")

    if carregado is not None:
        ranking = carregado.ranquear(feats, previsao_rosto)
        print("  ranking pelo CAMINHO DE PRODUCAO: " + ", ".join(
            f"{f.posicao}. {f.formato}" for f in ranking.top(3)
        ))
        print(f"  conjunto_entrada: {carregado.conjunto_entrada}")
        print(f"  supera o ranking fixo das 3 mais frequentes? {carregado.supera_ranking_fixo}")
    else:
        # O pacote recusa este conjunto de entrada, e e por isso que ele esta
        # aqui: o artefato nao entra em producao por engano. A inferencia abaixo
        # e montada a mao, so para provar que o estimador funciona.
        um = np.zeros(len(classes_rosto))
        um[classes_rosto.index(previsao_rosto.formato)] = 1.0
        X_um = pd.DataFrame(
            [list(linha.to_numpy(float)) + list(um)], columns=list(X_final.columns)
        )
        proba_um = estimador.predict_proba(X_um)[0]
        ordem = np.argsort(-proba_um)
        print(
            "  ranking com a entrada montada A MAO (o pacote nao serve este conjunto): "
            + ", ".join(f"{i}. {estimador.classes_[j]}" for i, j in enumerate(ordem[:3], 1))
        )
        print(
            "  ATENCAO: para servir este artefato, o pacote precisa conhecer o conjunto\n"
            f"           '{nome_conjunto}' e montar o one-hot a partir do argmax da previsao\n"
            "           de rosto. Servir probabilidades moles nele e descasamento silencioso."
        )


if __name__ == "__main__":
    main()
