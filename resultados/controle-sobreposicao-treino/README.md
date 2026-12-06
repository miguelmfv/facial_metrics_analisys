# Controle de sobreposição entre os dois conjuntos

Parte das fotografias do conjunto de armações é a mesma que treinou o
classificador de formato de rosto. Nessas linhas, a previsão de formato de rosto
que entra no classificador de armação é feita **dentro da amostra de treino** e é
mais confiante do que jamais será para uma fotografia nova. Isso favoreceria
exatamente as configurações que recebem o formato de rosto na entrada.

Este diretório mede o tamanho desse efeito.

## As bases recortadas

Identificação por `file_name`, que nas duas bases é derivado do conteúdo da
imagem — então o pareamento é por conteúdo, não por caminho.

| Arquivo | O que é |
|---|---|
| `base-visagismo-sem-imagens-do-treino.csv` | a base de avaliação do artigo (1.177 linhas, filtrada por visagismo) menos as 78 linhas sobrepostas: **1.099 linhas, 185 modelos** |
| `base-sem-imagens-do-treino.csv` | a base de 2.550 linhas, antes do filtro de visagismo, menos a sobreposição |
| `base-sem-treino-e-sem-contraditorios.csv` | a anterior, também sem os produtos arquivados sob dois formatos |
| `*--com-prob-rosto.csv` | as mesmas, com as colunas `p_rosto_*`, `rosto_top1` e `rosto_top2` acrescentadas |

O primeiro é produzido por `recortar_base_sem_sobreposicao.py`, na raiz do
repositório.

## As duas medições pareadas

Os dois subdiretórios são execuções do **mesmo script**
(`treinar_rf_base_visagismo.py`), com os **mesmos quatro folds** agrupados por
`model_id` e a **mesma semente 42**. A única diferença entre eles são as 78
linhas.

| Diretório | Base | Linhas | Modelos |
|---|---|---|---|
| `base-completa-referencia/` | base de avaliação do artigo | 1.177 | 186 |
| `sem-sobreposicao/` | a mesma, sem a sobreposição | 1.099 | 185 |

```bash
python recortar_base_sem_sobreposicao.py

python treinar_rf_base_visagismo.py \
    --saida-dir resultados/controle-sobreposicao-treino/base-completa-referencia

python treinar_rf_base_visagismo.py \
    --csv resultados/controle-sobreposicao-treino/base-visagismo-sem-imagens-do-treino.csv \
    --saida-dir resultados/controle-sobreposicao-treino/sem-sobreposicao
```

## O que as duas execuções mostram

| Configuração | Métrica | 1.177 linhas | 1.099 linhas |
|---|---|---|---|
| RF regularizada, 29 features + rosto one-hot (**a servida**) | acurácia | 0,416 | 0,427 |
| | top-3 | 0,903 | 0,904 |
| Tabela de consulta de cinco linhas | acurácia | 0,447 | 0,459 |
| | top-3 | 0,925 | 0,924 |

**A ordem entre as duas se mantém.** Tirar as 78 linhas move os números pouco, e
na mesma direção; a tabela de consulta permanece acima do classificador servido
nas duas métricas. A sobreposição, portanto, não é o que produz o resultado
negativo relatado — ele sobrevive ao controle.

A execução em `base-completa-referencia/` serve ainda de conferência: ela
reproduz, linha por linha, a tabela do classificador de armação publicada no
artigo.

## O que este controle não cobre

Só as configurações acima. As demais linhas da tabela do artigo não foram
medidas sem a sobreposição, e sobre elas nada se afirma aqui.

Para a entrada `29 features + probabilidades de rosto`, o mesmo controle está em
`../medicao-artefatos-novos/pareado-sem-contaminacao-resumo.json`, produzido por
`medir_pareado_sem_rosto.py --sem-fotos-do-treino`: 0,424 de acurácia e 0,889 de
top-3 nas 1.099 linhas, contra 0,422 e 0,889 nas 1.177.
