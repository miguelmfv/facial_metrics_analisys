# test-miguel-3 — Random Forest sem o formato de rosto na entrada

Execução de 29/11/2026, pedida pelo autor: prever o formato da armação usando
**somente** as classes de armação e as 29 features calculadas, sem nenhuma
coluna de formato de rosto — nem o `rosto_top1`, nem as probabilidades.

Script: `facial_metrics_analisys/treinar_rf_so_features.py`.

```bash
# base limpa por visagismo (1177 linhas)
.venv/Scripts/python treinar_rf_so_features.py --prefixo base-limpa

# base completa, mesmas 5 classes de armação (2550 linhas) — o controle
.venv/Scripts/python treinar_rf_so_features.py \
    --csv "resultados/test-miguel-1/review_com_prob_rosto.csv" --sep ";" \
    --prefixo base-completa
```

O script **confere e imprime** quais colunas ficaram fora, e aborta se sobrar
qualquer coluna com "rosto" no nome. Na base completa ele descartou as cinco
`p_rosto_*`; na base limpa, o `rosto_top1`. Mesmos dois Random Forest de
`legado/comparar_modelos.py`, mesma `StratifiedGroupKFold` de 4 folds agrupada
por `model_id`, seed 42.

## O resultado, lado a lado

| base | linhas | modelos | estimador | acurácia | acc. balanceada | f1 macro | top-3 |
|---|---|---|---|---|---|---|---|
| **limpa por visagismo** | 1177 | 186 | chute na majoritária | 0,295 | 0,200 | 0,091 | — |
| | | | RF (sua config) | **0,426** ±0,030 | **0,441** ±0,039 | 0,420 | **0,870** |
| | | | RF (mais regularizada) | 0,394 | 0,450 ±0,029 | 0,372 | 0,856 |
| **completa** | 2550 | 192 | chute na majoritária | 0,269 | 0,200 | 0,085 | — |
| | | | RF (sua config) | **0,270** ±0,009 | **0,242** ±0,015 | 0,237 | **0,720** |
| | | | RF (mais regularizada) | 0,262 | 0,249 ±0,014 | 0,234 | 0,721 |

Ganho sobre a própria referência de cada base, que é a comparação que vale:

| | base limpa | base completa |
|---|---|---|
| acurácia − chute na majoritária | **+0,131** | **+0,001** |
| acc. balanceada − acaso (0,200) | **+0,241** | **+0,042** |
| top-3 − lista fixa das 3 mais frequentes | **+0,079** | **−0,037** |

## A leitura

**Sem nenhuma coluna de rosto na entrada, a base limpa marca 0,426 e a completa
marca 0,270 — que é exatamente o chute na classe majoritária (0,269).** Mesmo
estimador, mesma validação, mesmas 29 features. Na base completa o modelo
sequer empata com uma lista fixa das 3 armações mais frequentes em top-3
(0,720 contra 0,757): ele é **pior** que uma lista chumbada.

Isso fecha a pergunta que motivou a rodada. O 0,426 da base limpa **não vem da
geometria facial**: vem da filtragem. As 29 features são a entrada do
classificador que produziu o `rosto_top1`, e foi o `rosto_top1` que decidiu
quais pares rosto↔armação sobreviveram à limpeza. A floresta recupera o formato
de rosto a partir das medidas e aplica a tabela — o mesmo sinal injetado,
chegando por um caminho mais longo.

Confirmação pela importância das features: as cinco primeiras na base limpa são
`larg_mandibula` (0,108), `ang_mand` (0,105), `ang_queixo` (0,081),
`larg_nariz` (0,078) e `larg_queixo` (0,065) — exatamente as medidas de
mandíbula e queixo em que o modelo de formato de rosto da rotulagem manual se
apoia. Não é coincidência: é a mesma informação.

**Consequência prática:** retirar o formato de rosto da entrada **não** torna a
métrica da base limpa independente da tabela de visagismo. Não existe, nesta
base, uma medida "limpa de circularidade" — a circularidade está no **rótulo**,
não na coluna de entrada. A única forma de medir associação sem ela é na base
completa, que é onde ficam os testes de permutação.

A classe `redondo` desaba aqui também: recall 0,04 (13 de 332) na base limpa.
Mesmo padrão do `test-miguel-2`.

## Arquivos

| prefixo | arquivos |
|---|---|
| `base-limpa--` | `metricas.csv`, `matriz-confusao.csv`, `importancias.csv`, `predicoes-fora-do-fold.csv`, `resumo.json` |
| `base-completa--` | os mesmos cinco |
| — | `Resultado RF so features -- base limpa.txt` e `-- base completa.txt`, saídas completas |

As predições fora-do-fold trazem arquivo, `model_id`, armação verdadeira,
prevista e se acertou — uma linha por foto, cada uma prevista pelo modelo que
não a viu no treino.
