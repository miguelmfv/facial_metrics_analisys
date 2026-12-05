"""Aplica o classificador de FORMATO DE ROSTO na base de armacoes e cruza com o visagismo.

Este script responde ao pedido do autor de 26/11/2026: rodar o `.joblib` de
formato de rosto em **todas** as fotos da base de armacoes e gravar um CSV com
arquivo, formato de rosto previsto, formato da armacao e as demais colunas,
para que a base possa ser **filtrada por visagismo** -- manter o par
rosto-armacao que a regra classica recomenda e excluir o resto.

O que o script faz, em ordem:

1. le o CSV de tipo de armacao (7 formatos) e o de forma de armacao (3 grupos),
   junta os dois por ``relative_path`` e confere que o cruzamento fecha;
2. calcula as 29 features com o **mesmo** ``vizo_rosto.features_faciais.extract``
   que a inferencia do app usa (D-50: o features_faciais.py e o .joblib sao um par);
3. preve o formato de rosto de cada foto, com a probabilidade de **cada** classe,
   nao so a vencedora -- a mitigacao minima registrada no doc de contexto, que
   permite filtrar depois por confianca;
4. cruza a predicao com a tabela prescritiva de ``vizo_rosto.visagismo`` e marca
   cada linha como compativel ou incompativel, em tres criterios de rigor;
5. grava tres saidas: o CSV de analise (sem landmarks), a base filtrada com
   **todas** as colunas originais (pronta para ``treinar_modelo_armacao.py``) e
   um resumo em JSON com as contagens que a monografia precisa declarar.

**O que este script nao esconde.** A filtragem e circular e isso esta medido,
nao suavizado:

- o rosto usado no filtro e **previsto**, nao observado. O classificador tem
  acuracia 0,57 (kappa 0,474) medida em 300 rostos rotulados a mao; aplicado a
  2.832 fotos e inferencia fora da amostra. Cerca de 4 em cada 10 exclusoes
  tendem a estar erradas, e o script imprime quantas linhas sobram em cada
  limiar de confianca para que a escolha do limiar seja declarada;
- a tabela de visagismo e um **rascunho nao revisado pelo autor** (ver o aviso
  no topo de ``visagismo.py``). Filtrar por ela injeta a regra no conjunto de
  treino: o modelo treinado depois reproduz a regra, nao encontra evidencia
  dela. O p = 0,176 do teste de permutacao nao e refutado por nada que saia
  daqui;
- o rosto **oval** tem regra para 6 dos 7 formatos de armacao, porque as fontes
  dizem que rosto oval acomoda quase tudo. Para essas linhas o filtro quase nao
  exclui nada, e a taxa de retencao por formato de rosto vai impressa por isso;
- o rosto **coracao**, que o modelo novo preve, **nao tem regra** na tabela. As
  linhas previstas como coracao ficam sem veredito (``sem_regra``), nao viram
  "incompativel" por omissao.

Uso tipico (na raiz do repositorio)::

    python aplicar_rosto_na_base_armacoes.py

Ou escolhendo o modelo e o limiar de confianca da base filtrada::

    python aplicar_rosto_na_base_armacoes.py \
        --modelo modelos/modelo_formato_rosto_rotulagem_manual.joblib \
        --limiar-confianca 0.5
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# O pacote vive em src/; permite rodar o script sem instalar o projeto.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from vizo_rosto import carregar  # noqa: E402
from vizo_rosto.features_faciais import extract  # noqa: E402
from vizo_rosto.visagismo import (  # noqa: E402
    AVISO_RASCUNHO,
    FORMATOS_ARMACAO_SEM_REGRA,
    REGRAS,
)

#: Nomes de classe do modelo que correspondem a uma chave diferente na tabela de
#: visagismo. A rotulagem manual usa "losango"; a tabela (e o modelo antigo de 4
#: classes) usa "diamante". Sao o mesmo formato -- a equivalencia ja estava
#: declarada em ``pipeline_rotulagem.EQUIVALENTES`` e e repetida aqui para que o
#: cruzamento nao dependa de o nome bater por coincidencia.
EQUIVALENTE_NA_TABELA: dict[str, str] = {
    "losango": "diamante",
    "diamante": "diamante",
    "oval": "oval",
    "quadrado": "quadrado",
    "redondo": "redondo",
    "coracao": "coracao",
}

#: Colunas de identificacao que saem na frente do CSV de analise.
REFERENCIAS: tuple[str, ...] = ("relative_path", "file_name", "frame_id")

#: Limiares de confianca reportados no resumo. Nao escolhem nada: existem para
#: que a escolha do autor seja feita com o numero de linhas na mao.
LIMIARES_REPORTADOS: tuple[float, ...] = (0.0, 0.30, 0.40, 0.50, 0.60, 0.70)


def ler_csv(caminho: Path, sep: str) -> pd.DataFrame:
    """Le um CSV de extracao, derrubando as colunas vazias do Excel."""
    if not caminho.is_file():
        raise SystemExit(f"CSV nao encontrado: {caminho}")
    df = pd.read_csv(caminho, sep=sep, index_col=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df


def juntar_tipo_e_forma(df_tipo: pd.DataFrame, df_forma: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta o grupo de forma da armacao (angular/curvo/especial) ao CSV de tipo.

    Os dois CSVs sao extracoes da **mesma** base com rotulo diferente na mesma
    coluna ``source_type``, o que e um convite a confundir um com o outro. A
    juncao e por ``relative_path`` e o script recusa seguir se ela nao fechar
    linha a linha: um cruzamento parcial silencioso contaminaria todo o resto.
    """
    forma = df_forma[["relative_path", "source_type"]].rename(
        columns={"source_type": "armacao_grupo_forma"}
    )
    duplicadas = forma["relative_path"].duplicated().sum()
    if duplicadas:
        raise SystemExit(
            f"O CSV de forma tem {duplicadas} 'relative_path' repetidos; a juncao "
            "por caminho nao e confiavel. Confira a extracao."
        )

    juntado = df_tipo.merge(forma, on="relative_path", how="left", validate="one_to_one")
    sem_forma = int(juntado["armacao_grupo_forma"].isna().sum())
    if sem_forma:
        raise SystemExit(
            f"{sem_forma} linhas do CSV de tipo nao tem correspondente no CSV de "
            "forma. Os dois CSVs deveriam cobrir as mesmas fotos."
        )
    return juntado


def extrair_features(df: pd.DataFrame, nomes_esperados: tuple[str, ...]) -> tuple[pd.DataFrame, pd.Series]:
    """Calcula as 29 features de cada linha, com o codigo da inferencia.

    Returns:
        A matriz na ordem de colunas que o modelo espera e um booleano por linha
        dizendo se as 29 features sairam todas finitas.

    Diferente do treino, aqui **nao se imputa mediana**. No treino existe coluna
    inteira para tirar mediana e isso e legitimo; aqui cada linha vai virar uma
    decisao de incluir ou excluir uma foto do conjunto, e preencher o que falta
    por mediana fabricaria um rosto que nao foi medido. Linha com feature nao
    finita sai marcada e fica fora da base filtrada, como o pacote faz na
    inferencia de uma medicao unica (D-56).
    """
    linhas: list[dict[str, float]] = []
    falhas = 0
    for _, linha in df.iterrows():
        try:
            linhas.append({str(k): float(v) for k, v in extract(linha).items()})
        except Exception:
            linhas.append({})
            falhas += 1

    X = pd.DataFrame(linhas, index=df.index).replace([np.inf, -np.inf], np.nan)
    faltando = [nome for nome in nomes_esperados if nome not in X.columns]
    if faltando:
        raise SystemExit(
            f"O extract() atual nao gerou as features {faltando}, que o modelo "
            "espera. O features_faciais.py e o .joblib precisam ser o mesmo par (D-50)."
        )
    X = X[list(nomes_esperados)]
    ok = X.notna().all(axis=1)
    if falhas:
        print(f"Aviso: extract() falhou em {falhas} de {len(df)} linhas.")
    nao_finitas = int((~ok).sum()) - falhas
    if nao_finitas > 0:
        print(f"Aviso: {nao_finitas} linhas tem alguma das 29 features nao finita.")
    return X, ok


def prever_em_lote(modelo: Any, X: pd.DataFrame, ok: pd.Series, prefixo: str) -> pd.DataFrame:
    """Preve o formato de rosto das linhas validas, com a probabilidade de cada classe.

    Args:
        modelo: o ``ModeloFormatoRosto`` carregado.
        X: as 29 features, na ordem do contrato.
        ok: quais linhas tem as 29 features finitas.
        prefixo: prefixo das colunas de saida, para nao colidir com o
            vocabulario da armacao (``quadrado`` e ``redondo`` sao nome de
            formato de rosto **e** de armacao).

    Returns:
        Previsto, confianca, margem, segunda opcao e uma coluna de probabilidade
        por classe. Linha invalida fica toda em ``NaN``/vazio.
    """
    classes = np.asarray(modelo.classes)
    colunas_prob = [f"{prefixo}_p_{classe}" for classe in classes]

    previsto = pd.Series("", index=X.index, dtype=object)
    segunda = pd.Series("", index=X.index, dtype=object)
    confianca = pd.Series(np.nan, index=X.index, dtype=float)
    margem = pd.Series(np.nan, index=X.index, dtype=float)
    probs = pd.DataFrame(np.nan, index=X.index, columns=colunas_prob, dtype=float)

    validas = X.index[ok]
    if len(validas):
        proba = modelo.estimador.predict_proba(X.loc[validas])
        probs.loc[validas, colunas_prob] = proba
        ordenado = np.argsort(proba, axis=1)
        linha = np.arange(len(proba))
        p_maior = proba[linha, ordenado[:, -1]]
        p_segunda = proba[linha, ordenado[:, -2]]
        previsto.loc[validas] = classes[ordenado[:, -1]]
        segunda.loc[validas] = classes[ordenado[:, -2]]
        confianca.loc[validas] = p_maior
        margem.loc[validas] = p_maior - p_segunda

    return pd.concat(
        [
            previsto.rename(f"{prefixo}_previsto"),
            confianca.rename(f"{prefixo}_confianca"),
            margem.rename(f"{prefixo}_margem"),
            segunda.rename(f"{prefixo}_segunda"),
            probs,
        ],
        axis=1,
    )


def cruzar_com_visagismo(rosto_previsto: pd.Series, armacao: pd.Series) -> pd.DataFrame:
    """Marca cada par (rosto previsto, armacao usada) contra a tabela prescritiva.

    Tres criterios de rigor, lado a lado, porque a tabela nao tem uma unica
    leitura defensavel e escolher uma em silencio seria esconder a escolha:

    ``visagismo_compativel``
        a armacao aparece em **qualquer** posicao do ranking daquele rosto.
    ``visagismo_compativel_top2``
        a armacao esta nas duas primeiras posicoes -- a leitura estrita, a que
        mais se parece com a regra classica "rosto quadrado pede armacao
        redonda".
    ``visagismo_compativel_convergente``
        a armacao vem de regra em que as duas fontes lidas **concordam**. E o
        unico criterio que nao depende de fonte unica nem de divergencia
        interna das fontes, e tambem o que exclui mais.

    Linha cujo rosto previsto nao tem regra (``coracao``) sai como ``sem_regra``
    nas tres colunas: nao e compativel nem incompativel, e contar como
    incompativel por omissao enviesaria o conjunto.
    """
    registros: list[dict[str, Any]] = []
    for previsto, formato_armacao in zip(rosto_previsto, armacao):
        chave = EQUIVALENTE_NA_TABELA.get(str(previsto).strip().lower(), str(previsto).strip().lower())
        regras = REGRAS.get(chave)
        base: dict[str, Any] = {
            "rosto_na_tabela": chave if previsto else "",
            "visagismo_tem_regra": bool(regras),
            "visagismo_compativel": "sem_regra",
            "visagismo_compativel_top2": "sem_regra",
            "visagismo_compativel_convergente": "sem_regra",
            "visagismo_posicao": np.nan,
            "visagismo_sustentacao": "",
            "visagismo_fontes": "",
            "visagismo_motivo": "",
        }
        if not regras:
            base["visagismo_motivo"] = (
                "formato de rosto sem regra declarada na tabela"
                if previsto
                else "rosto nao classificado"
            )
            registros.append(base)
            continue

        achada = next((r for r in regras if r.formato_armacao == str(formato_armacao)), None)
        if achada is None:
            base.update(
                visagismo_compativel=False,
                visagismo_compativel_top2=False,
                visagismo_compativel_convergente=False,
                visagismo_motivo=FORMATOS_ARMACAO_SEM_REGRA.get(
                    str(formato_armacao), "armacao fora do ranking deste formato de rosto"
                ),
            )
        else:
            base.update(
                visagismo_compativel=True,
                visagismo_compativel_top2=achada.posicao <= 2,
                visagismo_compativel_convergente=achada.sustentacao == "convergente",
                visagismo_posicao=achada.posicao,
                visagismo_sustentacao=achada.sustentacao,
                visagismo_fontes="+".join(achada.fontes),
                visagismo_motivo=achada.justificativa,
            )
        registros.append(base)
    return pd.DataFrame(registros, index=rosto_previsto.index)


def tabela_cruzada(df: pd.DataFrame, coluna_rosto: str) -> pd.DataFrame:
    """Contagem rosto previsto x formato de armacao, que e o quadro que o autor pediu."""
    return pd.crosstab(df[coluna_rosto], df["armacao_formato"], margins=True, margins_name="total")


def resumo_dos_limiares(df: pd.DataFrame, coluna_confianca: str, criterio: str) -> pd.DataFrame:
    """Quantas linhas sobram em cada limiar de confianca, por criterio de rigor."""
    linhas = []
    for limiar in LIMIARES_REPORTADOS:
        acima = df[df[coluna_confianca] >= limiar]
        mantidas = acima[acima[criterio] == True]  # noqa: E712 -- coluna com "sem_regra"
        linhas.append(
            {
                "limiar_confianca": limiar,
                "linhas_acima_do_limiar": int(len(acima)),
                "mantidas_pelo_filtro": int(len(mantidas)),
                "modelos_de_armacao_restantes": int(mantidas["frame_id"].nunique()),
                "classes_de_armacao_restantes": int(mantidas["armacao_formato"].nunique()),
                "fracao_da_base_original": round(len(mantidas) / len(df), 4),
            }
        )
    return pd.DataFrame(linhas)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv-tipo", default="arquivos_csv/faces-frame-type-frame-id.csv")
    ap.add_argument("--csv-forma", default="arquivos_csv/faces-frame-form-frame-id.csv")
    ap.add_argument("--sep", default=";")
    ap.add_argument(
        "--modelo",
        default="modelos/modelo_formato_rosto_rotulagem_manual.joblib",
        help="o .joblib de formato de rosto aplicado na base (default: o da rotulagem manual)",
    )
    ap.add_argument(
        "--modelo-comparacao",
        default="modelos/modelo_formato_rosto_sem_linhas_branco.joblib",
        help="segundo modelo, so para comparacao de colunas; '' desliga",
    )
    ap.add_argument(
        "--criterio",
        default="visagismo_compativel",
        choices=[
            "visagismo_compativel",
            "visagismo_compativel_top2",
            "visagismo_compativel_convergente",
        ],
        help="criterio de rigor que decide a base filtrada gravada",
    )
    ap.add_argument(
        "--limiar-confianca",
        type=float,
        default=0.0,
        help="confianca minima da predicao de rosto para a linha entrar na base filtrada",
    )
    ap.add_argument("--saida-dir", default="resultados/armacoes")
    args = ap.parse_args()

    df_tipo = ler_csv(Path(args.csv_tipo), args.sep)
    df_forma = ler_csv(Path(args.csv_forma), args.sep)
    df = juntar_tipo_e_forma(df_tipo, df_forma)
    df = df.rename(columns={"source_type": "armacao_formato"})
    print(
        f"Base de armacoes: {len(df)} fotos  |  modelos de armacao (frame_id): "
        f"{df['frame_id'].nunique()}  |  formatos de armacao: {df['armacao_formato'].nunique()}"
    )

    modelo = carregar(args.modelo, classes_esperadas=None)
    print(f"Modelo de rosto: {Path(args.modelo).name}  |  classes: {list(modelo.classes)}")

    X, ok = extrair_features(df, modelo.features)
    print(f"Features calculadas: {X.shape[1]} por foto  |  linhas validas: {int(ok.sum())} de {len(df)}")

    previsao = prever_em_lote(modelo, X, ok, prefixo="rosto")
    visagismo = cruzar_com_visagismo(previsao["rosto_previsto"], df["armacao_formato"])

    partes = [
        df[list(REFERENCIAS)],
        df[["armacao_formato", "armacao_grupo_forma"]],
        previsao,
        visagismo,
        pd.Series(ok, name="features_ok"),
    ]

    if args.modelo_comparacao:
        modelo2 = carregar(args.modelo_comparacao, classes_esperadas=None)
        print(
            f"Modelo de comparacao: {Path(args.modelo_comparacao).name}  |  "
            f"classes: {list(modelo2.classes)}"
        )
        X2, ok2 = (X, ok) if tuple(modelo2.features) == tuple(modelo.features) else extrair_features(
            df, modelo2.features
        )
        partes.append(prever_em_lote(modelo2, X2, ok2, prefixo="rosto_modelo_antigo"))

    # As 29 features entram no CSV de analise para que qualquer recorte posterior
    # (por FI, por circularidade) nao precise recalcular nada.
    partes.append(X)
    analise = pd.concat(partes, axis=1)

    saida_dir = Path(args.saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)

    caminho_analise = saida_dir / "rosto-x-armacao.csv"
    analise.to_csv(caminho_analise, index=False, encoding="utf-8")

    print(f"\n{'=' * 78}\nFORMATO DE ROSTO PREVISTO NA BASE DE ARMACOES\n{'=' * 78}")
    distribuicao = analise.loc[analise["features_ok"], "rosto_previsto"].value_counts()
    print(
        pd.DataFrame(
            {"linhas": distribuicao, "%": (distribuicao / distribuicao.sum() * 100).round(1)}
        ).to_string()
    )

    print(f"\n{'=' * 78}\nROSTO PREVISTO x FORMATO DA ARMACAO USADA (contagem)\n{'=' * 78}")
    cruzada = tabela_cruzada(analise[analise["features_ok"]], "rosto_previsto")
    print(cruzada.to_string())
    cruzada.to_csv(saida_dir / "cruzada-rosto-x-armacao.csv", encoding="utf-8")

    print(f"\n{'=' * 78}\nFILTRO POR VISAGISMO -- criterio '{args.criterio}'\n{'=' * 78}")
    for criterio in (
        "visagismo_compativel",
        "visagismo_compativel_top2",
        "visagismo_compativel_convergente",
    ):
        contagem = analise[criterio].value_counts()
        marca = " <= escolhido" if criterio == args.criterio else ""
        print(f"\n{criterio}{marca}:")
        print(contagem.to_string())

    print("\nRetencao por formato de rosto previsto (criterio escolhido):")
    validas = analise[analise["features_ok"]]
    retencao = (
        validas.assign(mantida=validas[args.criterio] == True)  # noqa: E712
        .groupby("rosto_previsto")
        .agg(linhas=("mantida", "size"), mantidas=("mantida", "sum"))
    )
    retencao["%_mantido"] = (retencao["mantidas"] / retencao["linhas"] * 100).round(1)
    print(retencao.to_string())
    retencao.to_csv(saida_dir / "retencao-por-rosto.csv", encoding="utf-8")

    print("\nLinhas restantes por limiar de confianca (criterio escolhido):")
    limiares = resumo_dos_limiares(validas, "rosto_confianca", args.criterio)
    print(limiares.to_string(index=False))
    limiares.to_csv(saida_dir / "limiares-de-confianca.csv", index=False, encoding="utf-8")

    # A base filtrada sai com TODAS as colunas originais, inclusive landmarks e
    # contornos, porque treinar_modelo_armacao.py recalcula as features a partir
    # delas. Sem os contornos, o CSV filtrado nao serve para treinar nada.
    mantida = (
        analise["features_ok"]
        & (analise[args.criterio] == True)  # noqa: E712
        & (analise["rosto_confianca"] >= args.limiar_confianca)
    )
    filtrada = df.loc[mantida].copy()
    filtrada["rosto_previsto"] = analise.loc[mantida, "rosto_previsto"]
    filtrada["rosto_confianca"] = analise.loc[mantida, "rosto_confianca"]
    filtrada["visagismo_posicao"] = analise.loc[mantida, "visagismo_posicao"]
    filtrada = filtrada.rename(columns={"armacao_formato": "source_type"})
    caminho_filtrada = saida_dir / "base-filtrada-visagismo.csv"
    filtrada.to_csv(caminho_filtrada, sep=args.sep, index=False, encoding="utf-8")

    print(f"\n{'=' * 78}\nBASE FILTRADA GRAVADA\n{'=' * 78}")
    print(
        f"{len(filtrada)} de {len(df)} fotos ({len(filtrada) / len(df) * 100:.1f}%)  |  "
        f"modelos de armacao: {filtrada['frame_id'].nunique()} de {df['frame_id'].nunique()}"
    )
    print("\nLinhas e modelos distintos por classe de armacao na base filtrada:")
    por_classe = (
        pd.DataFrame({"classe": filtrada["source_type"], "grupo": filtrada["frame_id"]})
        .groupby("classe")
        .agg(linhas=("grupo", "size"), modelos=("grupo", "nunique"))
        .sort_values("linhas", ascending=False)
    )
    print(por_classe.to_string())
    minimo = int(por_classe["modelos"].min()) if len(por_classe) else 0
    if minimo < 4:
        print(
            f"\nATENCAO: a classe de armacao mais rara da base filtrada tem {minimo} "
            "modelos distintos, menos que os 4 folds do StratifiedGroupKFold. "
            "O treino agrupado por frame_id vai exigir --excluir nessa classe ou "
            "menos folds."
        )

    resumo = {
        "gerado_em": date.today().isoformat(),
        "aviso_visagismo": AVISO_RASCUNHO,
        "entrada": {
            "csv_tipo": str(args.csv_tipo),
            "csv_forma": str(args.csv_forma),
            "linhas": int(len(df)),
            "modelos_de_armacao": int(df["frame_id"].nunique()),
        },
        "modelo_rosto": {
            "arquivo": Path(args.modelo).name,
            "classes": list(modelo.classes),
            "linhas_validas": int(ok.sum()),
        },
        "distribuicao_rosto_previsto": {str(k): int(v) for k, v in distribuicao.items()},
        "filtro": {
            "criterio": args.criterio,
            "limiar_confianca": args.limiar_confianca,
            "linhas_mantidas": int(len(filtrada)),
            "modelos_de_armacao_mantidos": int(filtrada["frame_id"].nunique()),
            "por_classe_de_armacao": {
                str(i): {"linhas": int(r.linhas), "modelos": int(r.modelos)}
                for i, r in por_classe.iterrows()
            },
        },
        "contagem_por_criterio": {
            criterio: {str(k): int(v) for k, v in analise[criterio].value_counts().items()}
            for criterio in (
                "visagismo_compativel",
                "visagismo_compativel_top2",
                "visagismo_compativel_convergente",
            )
        },
        "limiares_de_confianca": limiares.to_dict(orient="records"),
        "ressalva_metodologica": (
            "A base filtrada responde a pergunta B (um modelo reproduz a regra de "
            "visagismo a partir da geometria facial?), nao a pergunta A (as pessoas "
            "usam a armacao que o visagismo recomenda?). O p = 0,176 do teste de "
            "permutacao sobre a base completa nao e refutado por nenhuma metrica "
            "obtida sobre esta base filtrada, e as duas medidas tem de ser "
            "reportadas lado a lado."
        ),
    }
    (saida_dir / "resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nSaidas em {saida_dir}:")
    for nome in (
        "rosto-x-armacao.csv",
        "base-filtrada-visagismo.csv",
        "cruzada-rosto-x-armacao.csv",
        "retencao-por-rosto.csv",
        "limiares-de-confianca.csv",
        "resumo.json",
    ):
        caminho = saida_dir / nome
        print(f"  {caminho}  ({caminho.stat().st_size / 1024:.0f} KiB)")

    print(f"\n{'!' * 78}\n{AVISO_RASCUNHO}\n{'!' * 78}")


if __name__ == "__main__":
    main()
