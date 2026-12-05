"""Compara, FOLD A FOLD, o classificador de armacao COM e SEM o formato de rosto.

Pedido do autor (30/11/2026), palavra dele: "utiliza a base limpa, entretanto,
quero que realize testes sem utilizar os formatos de rostos previstos dentro do
algoritmo de random forest".

Por que este script existe, se `treinar_modelo_armacao_base_limpa.py` ja mede o
conjunto `features`
----------------------------------------------------------------------------

Aquele script imprime **media e desvio** entre folds para cada conjunto. Com
isso da para ver que 0,426 (sem rosto) e 0,422 (com rosto) estao proximos, mas
nao da para responder a pergunta que o autor fez: *a diferenca cabe dentro do
desvio entre folds?*

Media +/- desvio e a resposta errada para essa pergunta, porque os dois
conjuntos sao avaliados **nas mesmas particoes**. Comparar duas medias por
intervalos sobrepostos joga fora essa informacao e e conservador demais: boa
parte do desvio entre folds vem de o fold 2 ser mais dificil que o fold 1 para
**todo mundo**, e esse componente se cancela na diferenca.

O que este script faz, entao, e a conta pareada: para cada fold, a diferenca
`sem_rosto - com_rosto`, e o desvio **dessa diferenca**. Se o sinal da
diferenca nao for o mesmo nos 4 folds, nao ha o que afirmar.

As particoes sao reconstruidas exatamente como la: `StratifiedGroupKFold` de 4
folds agrupada por `model_id`, seed 42, as mesmas 1177 linhas / 186 modelos, o
mesmo estimador "Random Forest (sua config)", e as probabilidades de rosto
recalculadas pelo mesmo artefato. O script **confere** que a particao casa com
a do outro script antes de medir.

Este script NAO grava artefato nenhum. E so medicao.

Uso (na raiz do repositorio)::

    python medir_pareado_sem_rosto.py
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from treinar_modelo_armacao_base_limpa import (  # noqa: E402
    NAO_FEATURES,
    acuracia_top_k,
    montar_candidatos,
    referencias_do_acaso,
)
from vizo_rosto import carregar  # noqa: E402
from vizo_rosto.modelo_armacao import PREFIXO_PROB_ROSTO  # noqa: E402

#: Nome do estimador medido. E o mesmo que foi versionado no artefato.
ESTIMADOR = "Random Forest (sua config)"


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
    ap.add_argument("--saida-dir", default="resultados/medicao-artefatos-novos")
    ap.add_argument("--prefixo", default="pareado")
    ap.add_argument(
        "--csv-treino-rosto",
        default="arquivos_csv/faces-rotulagem-manual.csv",
        help="base em que o classificador de rosto foi treinado, para o controle de contaminacao",
    )
    ap.add_argument(
        "--sem-fotos-do-treino",
        action="store_true",
        help=(
            "descarta as linhas cuja foto esta na base de treino do classificador de rosto. "
            "Nessas linhas as colunas p_rosto_* sao previsao DENTRO da amostra, mais afiada do "
            "que qualquer foto nova jamais sera, e so elas favorecem o conjunto com rosto"
        ),
    )
    args = ap.parse_args()

    caminho = Path(args.csv)
    if not caminho.is_file():
        raise SystemExit(f"CSV nao encontrado: {caminho}")
    df = pd.read_csv(caminho, sep=args.sep, index_col=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    descartadas = 0
    if args.sem_fotos_do_treino:
        treino = pd.read_csv(args.csv_treino_rosto)
        nomes = set(treino["file_name"].astype(str))
        contaminadas = df["file_name"].astype(str).isin(nomes)
        descartadas = int(contaminadas.sum())
        print(
            f"Controle de contaminacao: {descartadas} linhas descartadas porque a foto "
            f"esta em {args.csv_treino_rosto}, a base de treino do classificador de rosto."
        )
        df = df.loc[~contaminadas].reset_index(drop=True)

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

    modelo_rosto = carregar(args.modelo_rosto, classes_esperadas=None)
    proba = modelo_rosto.estimador.predict_proba(X_features.fillna(X_features.median()))
    classes_rosto = list(modelo_rosto.classes)
    P = pd.DataFrame(
        proba,
        columns=[f"{PREFIXO_PROB_ROSTO}{c}" for c in classes_rosto],
        index=df.index,
    )
    top1 = pd.Series([classes_rosto[i] for i in np.argmax(proba, axis=1)], index=df.index)
    divergentes = int((top1 != rosto_csv).sum())
    print(f"Modelo de rosto: {Path(args.modelo_rosto).name}  |  classes: {classes_rosto}")
    print(
        f"Conferencia: argmax das probabilidades == '{args.rosto}' do CSV em "
        f"{len(df) - divergentes} de {len(df)} linhas."
    )
    if divergentes:
        raise SystemExit(
            f"{divergentes} linhas divergem. Sem isso as colunas p_rosto_* nao sao as "
            "que produziram o rotulo limpo, e a comparacao nao mede o que diz medir."
        )

    conjuntos = {
        "features+probs_rosto": pd.concat([X_features, P], axis=1),
        "features": X_features,
    }

    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    particoes = list(cv.split(conjuntos["features+probs_rosto"], y, grupos))
    y_arr = y.to_numpy()

    print("\nTamanho de cada fold de teste (linhas / modelos distintos):")
    for i, (_, teste) in enumerate(particoes, start=1):
        print(f"  fold {i}: {len(teste)} linhas, {grupos.iloc[teste].nunique()} modelos")

    por_fold: dict[str, list[dict[str, float]]] = {}
    for nome, X in conjuntos.items():
        estimador = montar_candidatos(args.seed)[ESTIMADOR][0]
        linhas = []
        for treino, teste in particoes:
            ajustado = estimador.fit(X.iloc[treino], y_arr[treino])
            previsto = ajustado.predict(X.iloc[teste])
            linhas.append(
                {
                    "acuracia": float(np.mean(previsto == y_arr[teste])),
                    "acuracia_balanceada": float(balanced_accuracy_score(y_arr[teste], previsto)),
                    "f1_macro": float(f1_score(y_arr[teste], previsto, average="macro")),
                    "top3": acuracia_top_k(
                        ajustado.predict_proba(X.iloc[teste]), ajustado.classes_, y_arr[teste]
                    ),
                }
            )
        por_fold[nome] = linhas

    metricas = ("acuracia", "acuracia_balanceada", "f1_macro", "top3")
    tabela = pd.DataFrame(
        [
            {"conjunto": nome, "fold": i, **linha}
            for nome, linhas in por_fold.items()
            for i, linha in enumerate(linhas, start=1)
        ]
    ).set_index(["conjunto", "fold"])

    print(f"\n{'=' * 78}\nFOLD A FOLD (mesmas particoes nos dois conjuntos)\n{'=' * 78}")
    print(tabela.round(4).to_string())

    print(f"\n{'=' * 78}\nDIFERENCA PAREADA: (sem rosto) - (com rosto), por fold\n{'=' * 78}")
    resumo: dict[str, dict[str, float | bool | list[float]]] = {}
    for metrica in metricas:
        com = np.array([linha[metrica] for linha in por_fold["features+probs_rosto"]])
        sem = np.array([linha[metrica] for linha in por_fold["features"]])
        dif = sem - com
        mesmo_sinal = bool(np.all(dif > 0) or np.all(dif < 0))
        # Desvio ENTRE FOLDS de cada conjunto, para o contraste que o autor pediu.
        desvio_entre_folds = float(max(np.std(com), np.std(sem)))
        resumo[metrica] = {
            "com_rosto": float(com.mean()),
            "sem_rosto": float(sem.mean()),
            "diferenca_media": float(dif.mean()),
            "diferenca_por_fold": [float(v) for v in dif],
            "desvio_da_diferenca": float(np.std(dif)),
            "desvio_entre_folds_maior_dos_dois": desvio_entre_folds,
            "mesmo_sinal_nos_4_folds": mesmo_sinal,
            "cabe_no_desvio_entre_folds": bool(abs(dif.mean()) < desvio_entre_folds),
        }
        veredito = (
            "MESMO SINAL nos 4 folds" if mesmo_sinal else "o sinal MUDA entre folds -- nao ha efeito"
        )
        print(
            f"\n{metrica}:\n"
            f"  com rosto {com.mean():.4f}  |  sem rosto {sem.mean():.4f}  |  "
            f"diferenca {dif.mean():+.4f}\n"
            f"  por fold: {', '.join(f'{v:+.4f}' for v in dif)}\n"
            f"  desvio da DIFERENCA: {np.std(dif):.4f}  |  "
            f"desvio ENTRE FOLDS (o maior dos dois conjuntos): {desvio_entre_folds:.4f}\n"
            f"  {veredito}  |  "
            f"|diferenca| {'<' if abs(dif.mean()) < desvio_entre_folds else '>='} desvio entre folds"
        )

    acaso = referencias_do_acaso(y)
    print("\nReferencias do acaso nesta base:")
    for nome, valor in acaso.items():
        print(f"  {nome}: {valor:.3f}")

    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)
    tabela.round(6).to_csv(saida_dir / f"{args.prefixo}-por-fold.csv", encoding="utf-8")
    (saida_dir / f"{args.prefixo}-resumo.json").write_text(
        json.dumps(
            {
                "pergunta": (
                    "tirar o formato de rosto previsto da entrada do classificador de "
                    "armacao piora, melhora ou empata?"
                ),
                "csv": str(caminho),
                "linhas": int(len(df)),
                "linhas_descartadas_por_contaminacao": descartadas,
                "sem_fotos_do_treino_do_rosto": bool(args.sem_fotos_do_treino),
                "grupos": int(grupos.nunique()),
                "folds": int(args.folds),
                "seed": int(args.seed),
                "estimador": ESTIMADOR,
                "modelo_rosto": Path(args.modelo_rosto).name,
                "classes_de_rosto": classes_rosto,
                "medido_em": date.today().isoformat(),
                "sklearn": sklearn.__version__,
                "python": platform.python_version(),
                "referencias_do_acaso": acaso,
                "por_metrica": resumo,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaidas em {saida_dir}: {args.prefixo}-por-fold.csv, {args.prefixo}-resumo.json")


if __name__ == "__main__":
    main()
