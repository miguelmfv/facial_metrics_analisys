"""Refaz a avaliacao do classificador de ROSTO sem imagem identica em treino e teste.

Ponto 4 das orientacoes de revisao do orientador (03/12/2026), palavra dele:
"Caso imagens identicas tenham ficado no treinamento e no teste, a avaliacao
afetada precisa ser refeita. Nao basta deixar essa correcao como trabalho
futuro."

O que estava errado
-------------------

`medir_modelo_rosto_rotulagem_manual.py` valida com ``StratifiedKFold`` simples,
sem agrupar por imagem. Dentro das 300 faces da rotulagem manual existem **9
pares de nome-hash que sao comprovadamente a mesma imagem** -- as 29 features
batem ate 1e-9, e na verdade batem exatamente (diferenca maxima 0,0). Sem
agrupamento, as duas copias de um par podem cair uma no treino e outra no teste,
e ali o modelo nao generaliza: ele reconhece uma linha que ja viu.

Este script **nao altera** o script antigo nem nada em ``legado/``, e nao grava
artefato nenhum em ``modelos/``.

POR QUE "REMOVER UMA COPIA DE CADA PAR" NAO E UMA OPERACAO UNICA
----------------------------------------------------------------

Em **4 dos 9 pares o autor rotulou a mesma foto de forma diferente**, sem saber
que revia a mesma imagem (`0f6068ff` losango/oval, `10548b98` losango/quadrado,
`2fa8dd6b` losango/quadrado, `5d5d2d30` redondo/losango). Nesses 4, *qual* copia
fica muda o rotulo da linha que sobra, e portanto muda a medida. Dizer "removi
uma copia" sem dizer qual seria esconder uma escolha que mexe no numero.

Por isso o script tem quatro estrategias, e o relatorio reporta mais de uma:

``primeira``
    fica a primeira ocorrencia de cada par na ordem do CSV. 291 faces. E a
    leitura literal do pedido, e e o numero de manchete.
``segunda``
    fica a segunda ocorrencia. 291 faces. Serve para medir **quanto** a escolha
    arbitraria mexe no resultado.
``sem-discordantes``
    descarta as DUAS copias dos pares cujo rotulo discorda, e uma copia dos que
    concordam. Responde "e se nao confiarmos em nenhum dos dois rotulos?".
``agrupado``
    mantem as 300 linhas e usa ``StratifiedGroupKFold`` agrupando as copias de
    um par no mesmo fold. E a correcao alternativa: nao joga dado fora e
    tambem torna o vazamento impossivel. Serve de conferencia -- se as duas
    correcoes caem no mesmo lugar, o numero e robusto.

Em todas, as linhas de base do acaso sao medidas NOS MESMOS FOLDS, e nao
calculadas das proporcoes.

Uso (na raiz do repositorio)::

    python medir_rosto_sem_imagens_duplicadas.py --estrategia primeira
    python medir_rosto_sem_imagens_duplicadas.py --estrategia primeira \\
        --alvo source_type --prefixo rotulo-de-pasta
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vizo_rosto.features_faciais import build  # noqa: E402

ESTRATEGIAS = ("primeira", "segunda", "sem-discordantes", "agrupado")


def montar_rf(seed: int) -> RandomForestClassifier:
    """O estimador exato de ``legado/modelo_formato_rosto.py``, sem alteracao.

    Copiado de proposito em vez de importado: o protocolo tem de continuar
    identico mesmo que alguem mexa naquele script, e e justamente a comparacao
    com a medida antiga que da sentido a esta.
    """
    return RandomForestClassifier(
        500,
        max_depth=10,
        min_samples_leaf=20,
        random_state=seed,
        max_features=0.3,
        class_weight="balanced_subsample",
    )


def achar_pares_identicos(X: pd.DataFrame, tolerancia: float) -> list[tuple[int, int, float]]:
    """Pares de linhas cujas 29 features batem dentro da tolerancia.

    E o mesmo criterio que a auditoria de 27/11 usou, e por isso a tolerancia
    e argumento: mudar o critério calado invalidaria a comparacao.
    """
    A = X.to_numpy(dtype=float)
    pares = []
    for i, j in itertools.combinations(range(len(A)), 2):
        dmax = float(np.abs(A[i] - A[j]).max())
        if dmax <= tolerancia:
            pares.append((i, j, dmax))
    return pares


def aplicar_estrategia(
    estrategia: str,
    pares: list[tuple[int, int, float]],
    y: pd.Series,
    n: int,
) -> tuple[np.ndarray, np.ndarray | None, list[int]]:
    """Devolve (mascara das linhas que ficam, grupos ou None, linhas descartadas)."""
    fica = np.ones(n, dtype=bool)
    grupos = None

    if estrategia == "primeira":
        for _, j, _ in pares:
            fica[j] = False
    elif estrategia == "segunda":
        for i, _, _ in pares:
            fica[i] = False
    elif estrategia == "sem-discordantes":
        for i, j, _ in pares:
            if y.iloc[i] != y.iloc[j]:
                fica[i] = False
                fica[j] = False
            else:
                fica[j] = False
    elif estrategia == "agrupado":
        # Nenhuma linha sai. O grupo de cada linha e ela mesma, menos as copias
        # de um par, que recebem o mesmo grupo e caem juntas no mesmo fold.
        g = np.arange(n)
        for i, j, _ in pares:
            g[j] = g[i]
        grupos = g
    else:
        raise SystemExit(f"estrategia desconhecida: {estrategia}")

    return fica, grupos, [int(k) for k in np.flatnonzero(~fica)]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", default="arquivos_csv/faces-rotulagem-manual.csv")
    ap.add_argument("--alvo", default="rotulo_validado")
    ap.add_argument("--estrategia", default="primeira", choices=ESTRATEGIAS)
    ap.add_argument("--tolerancia", type=float, default=1e-9)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida-dir", default="resultados/medicao-sem-duplicatas")
    ap.add_argument("--prefixo", default=None, help="default: derivado da estrategia e do alvo")
    args = ap.parse_args()

    caminho = Path(args.csv)
    if not caminho.is_file():
        raise SystemExit(f"CSV nao encontrado: {caminho}")

    df, X = build(str(caminho))
    y_todas = df[args.alvo].astype(str)
    print(f"CSV: {caminho}")
    print(f"Linhas no CSV: {len(df)}  |  features: {X.shape[1]}  |  alvo: {args.alvo}")

    # ------------------------------------------------------------------ 1
    pares = achar_pares_identicos(X, args.tolerancia)
    print(f"\n{'=' * 78}\nPARES DE IMAGEM IDENTICA (29 features batendo ate {args.tolerancia:g})\n{'=' * 78}")
    print(f"pares encontrados: {len(pares)}")
    dmax_geral = max((d for _, _, d in pares), default=float("nan"))
    print(f"maior diferenca absoluta dentro de um par: {dmax_geral:g}")
    discordantes = 0
    for i, j, d in pares:
        igual = y_todas.iloc[i] == y_todas.iloc[j]
        discordantes += 0 if igual else 1
        print(
            f"  {df['file_name'].iloc[i]:40s} linhas {i:3d}/{j:3d}  "
            f"{args.alvo}: {y_todas.iloc[i]} / {y_todas.iloc[j]}  "
            f"-> {'IGUAL' if igual else 'DISCORDA'}  (dmax {d:g})"
        )
    print(f"\npares em que o rotulo '{args.alvo}' discorda entre as duas copias: {discordantes}")
    if len(pares) != 9:
        print(
            f"\nATENCAO: o registro do projeto diz 9 pares e aqui sairam {len(pares)}.\n"
            "         Pare e confira antes de usar qualquer numero abaixo."
        )

    # ------------------------------------------------------------------ 2
    fica, grupos, descartadas = aplicar_estrategia(args.estrategia, pares, y_todas, len(df))
    Xf = X.loc[fica].reset_index(drop=True)
    yf = y_todas.loc[fica].reset_index(drop=True)
    dff = df.loc[fica].reset_index(drop=True)
    grupos_f = None if grupos is None else grupos[fica]

    print(f"\n{'=' * 78}\nESTRATEGIA: {args.estrategia}\n{'=' * 78}")
    print(f"linhas descartadas: {len(descartadas)}  ->  ficam {len(Xf)} faces")
    if descartadas:
        print("arquivos descartados: " + ", ".join(df["file_name"].iloc[k] for k in descartadas))
    if grupos_f is not None:
        print(
            f"grupos distintos: {len(np.unique(grupos_f))} para {len(Xf)} linhas "
            "(as copias de um par compartilham grupo)"
        )

    print(f"\nDistribuicao de '{args.alvo}' nas {len(yf)} faces:")
    print(yf.value_counts().to_string())

    # ------------------------------------------------------------------ 3
    y_arr = yf.to_numpy()
    if grupos_f is None:
        cv = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
        particoes = list(cv.split(Xf, yf))
        nome_cv = f"StratifiedKFold({args.folds}, shuffle, seed {args.seed})"
    else:
        cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        particoes = list(cv.split(Xf, yf, grupos_f))
        nome_cv = f"StratifiedGroupKFold({args.folds}, shuffle, seed {args.seed}), grupo = imagem"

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
        previsto_total = np.empty(len(Xf), dtype=object)
        for treino, teste in particoes:
            ajustado = estimador.fit(Xf.iloc[treino], y_arr[treino])
            previsto = ajustado.predict(Xf.iloc[teste])
            previsto_total[teste] = previsto
            acc.append(float(np.mean(previsto == y_arr[teste])))
            bal.append(float(balanced_accuracy_score(y_arr[teste], previsto)))
            f1m.append(float(f1_score(y_arr[teste], previsto, average="macro")))
        fora_do_fold[nome] = previsto_total
        cobertas = previsto_total != None  # noqa: E711 -- linhas que algum fold previu
        linhas.append(
            {
                "estimador": nome,
                "acuracia": float(np.mean(acc)),
                "acuracia_desvio": float(np.std(acc)),
                "acuracia_balanceada": float(np.mean(bal)),
                "acuracia_balanceada_desvio": float(np.std(bal)),
                "f1_macro": float(np.mean(f1m)),
                "kappa_cohen": float(
                    cohen_kappa_score(y_arr[cobertas], previsto_total[cobertas])
                ),
                "acuracia_por_fold": [round(v, 4) for v in acc],
            }
        )

    tabela = pd.DataFrame(linhas).set_index("estimador")
    print(f"\n{'=' * 78}\nMEDIDO -- {nome_cv}\n{'=' * 78}")
    print(tabela.drop(columns=["acuracia_por_fold"]).round(4).to_string())
    print("\nAcuracia por fold:")
    for linha in linhas:
        print(f"  {linha['estimador']:38s} {linha['acuracia_por_fold']}")

    rf_nome = "Random Forest (config do artefato)"
    maj_nome = "Baseline: classe majoritaria"
    print(
        f"\nGanho sobre o chute na classe majoritaria, medido nos mesmos folds:\n"
        f"  acuracia: {tabela.loc[rf_nome, 'acuracia'] - tabela.loc[maj_nome, 'acuracia']:+.4f}"
        f"  (desvio entre folds do RF: {tabela.loc[rf_nome, 'acuracia_desvio']:.4f})\n"
        f"  acuracia balanceada: "
        f"{tabela.loc[rf_nome, 'acuracia_balanceada'] - tabela.loc[maj_nome, 'acuracia_balanceada']:+.4f}"
    )

    rotulos = sorted(yf.unique())
    matriz = pd.DataFrame(
        confusion_matrix(y_arr, fora_do_fold[rf_nome], labels=rotulos),
        index=rotulos,
        columns=rotulos,
    )
    print("\nMatriz de confusao fora do fold (linhas = real, colunas = previsto):")
    print(matriz.to_string())
    print("\n" + classification_report(y_arr, fora_do_fold[rf_nome], zero_division=0))

    # ------------------------------------------------------------------ 4
    prefixo = args.prefixo or f"{args.estrategia}--{args.alvo.replace('_', '-')}"
    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)
    tabela.drop(columns=["acuracia_por_fold"]).round(6).to_csv(
        saida_dir / f"{prefixo}--metricas.csv", encoding="utf-8"
    )
    matriz.to_csv(saida_dir / f"{prefixo}--matriz-confusao.csv", encoding="utf-8")
    pd.DataFrame(
        {
            "relative_path": dff["relative_path"],
            "file_name": dff["file_name"],
            "verdadeiro": y_arr,
            "previsto": fora_do_fold[rf_nome],
            "acertou": y_arr == fora_do_fold[rf_nome],
        }
    ).to_csv(saida_dir / f"{prefixo}--predicoes-fora-do-fold.csv", index=False)
    pd.DataFrame(
        [
            {
                "file_name": df["file_name"].iloc[i],
                "linha_a": i,
                "linha_b": j,
                "dmax_features": d,
                "rotulo_validado_a": df["rotulo_validado"].iloc[i],
                "rotulo_validado_b": df["rotulo_validado"].iloc[j],
                "source_type_a": df["source_type"].iloc[i],
                "source_type_b": df["source_type"].iloc[j],
                "relative_path_a": df["relative_path"].iloc[i],
                "relative_path_b": df["relative_path"].iloc[j],
            }
            for i, j, d in pares
        ]
    ).to_csv(saida_dir / "pares-de-imagem-identica.csv", index=False, encoding="utf-8")
    (saida_dir / f"{prefixo}--resumo.json").write_text(
        json.dumps(
            {
                "motivo": (
                    "ponto 4 da revisao do orientador: imagem identica em treino e teste; "
                    "a avaliacao afetada precisa ser refeita"
                ),
                "csv": str(caminho),
                "alvo": args.alvo,
                "estrategia": args.estrategia,
                "validacao": nome_cv,
                "tolerancia_features": args.tolerancia,
                "pares_identicos": len(pares),
                "maior_diferenca_dentro_de_par": dmax_geral,
                "pares_com_rotulo_discordante": discordantes,
                "linhas_no_csv": int(len(df)),
                "linhas_medidas": int(len(Xf)),
                "linhas_descartadas": len(descartadas),
                "arquivos_descartados": [df["file_name"].iloc[k] for k in descartadas],
                "distribuicao": {k: int(v) for k, v in yf.value_counts().items()},
                "folds": int(args.folds),
                "seed": int(args.seed),
                "medido_em": date.today().isoformat(),
                "sklearn": sklearn.__version__,
                "python": platform.python_version(),
                "medido_nos_mesmos_folds": linhas,
                "nenhum_artefato_gravado": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaidas em {saida_dir} com o prefixo '{prefixo}--'.")


if __name__ == "__main__":
    main()
