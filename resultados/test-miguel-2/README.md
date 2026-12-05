# test-miguel-2 — Random Forest na base limpa por visagismo

Execução de 26/11/2026, pedida pelo autor. Script:
`facial_metrics_analisys/treinar_rf_base_visagismo.py` (de bancada).

```bash
.venv/Scripts/python treinar_rf_base_visagismo.py
```

## Entrada

`resultados/test-miguel-1/teste-miguel-visagismo-rostoEarmacao - review_com_prob_rosto.csv`,
limpo pelo autor segundo uma tabela de visagismo de fonte própria. **1177 de
2550 linhas** (46,2% do `test-miguel-1`), 186 modelos de armação, 5 classes de
armação. As colunas `p_rosto_*` e `rosto_top2` foram removidas por ele; a
entrada categórica é `rosto_top1`, em one-hot.

Alvo: `frame_shape`. Grupo da validação cruzada: `model_id`
(`StratifiedGroupKFold`, 4 folds, seed 42) — o mesmo esquema dos testes
anteriores, pelo mesmo motivo: 1177 fotos de 186 produtos, e sem agrupar a
acurácia sobe por memorização do produto.

Armação: retangular 347 (55 modelos) | redondo 332 (47) | quadrado 252 (50) |
ovalado 157 (32) | aviador 89 (11).
`rosto_top1`: oval 415 | losango 285 | redondo 233 | quadrado 205 | coração 39.

9 dos 186 modelos de armação aparecem em mais de uma classe de armação — rótulo
ambíguo que vem da origem do dataset, não desta limpeza.

## A tabela que a base carrega

Lida de volta a partir dos dados (`tabela-rosto-x-armacao-na-base-limpa.csv`):

| `rosto_top1` | aviador | ovalado | quadrado | redondo | retangular |
|---|---|---|---|---|---|
| coração | **39** | 0 | 0 | 0 | 0 |
| losango | 33 | 0 | 0 | 115 | **137** |
| oval | 17 | 71 | **117** | 98 | 112 |
| quadrado | 0 | 86 | 0 | **119** | 0 |
| redondo | 0 | 0 | **135** | 0 | 98 |

Cada formato de rosto sobreviveu com 1 a 5 formatos de armação. Por isso o
rótulo da armação passou a ser, em grande parte, função do formato do rosto — e
é isso que os números abaixo medem.

## Resultado medido (4 folds agrupados por `model_id`)

| conjunto | estimador | acurácia | acc. balanceada | f1 macro | top-3 |
|---|---|---|---|---|---|
| só features | Baseline: classe majoritária | 0,295 | 0,200 | 0,091 | — |
| só features | RF (sua config) | 0,426 ±0,030 | 0,441 ±0,039 | 0,420 | 0,870 |
| só features | RF (mais regularizada) | 0,394 | 0,450 ±0,029 | 0,372 | 0,856 |
| **features + rosto_top1** | **RF (sua config)** | **0,443 ±0,014** | **0,463 ±0,023** | **0,441** | **0,896** |
| **features + rosto_top1** | **RF (mais regularizada)** | 0,416 | **0,476 ±0,028** | 0,396 | 0,903 |
| features + rosto_top1 | **Tabela de consulta** | **0,447 ±0,003** | 0,411 | 0,399 | **0,925** |
| só rosto_top1 | RF (sua config) | 0,394 | 0,460 ±0,017 | 0,366 | 0,893 |
| só rosto_top1 | RF (mais regularizada) | 0,376 | 0,461 ±0,018 | 0,332 | 0,874 |

Referências: acurácia uniforme 0,200 | por proporção 0,236 | classe majoritária
0,295 | top-3 do ranking fixo das 3 maiores 0,791. **Teto do formato de rosto
sozinho nesta base: 0,465** — nenhum modelo que use apenas `rosto_top1` pode
passar disso.

"Tabela de consulta" não é um modelo: aprende no fold de treino qual armação é a
mais frequente para cada formato de rosto e responde isso no teste. São cinco
linhas de tabela.

## O que esses números dizem

1. **A limpeza fez o número subir muito.** De 0,27 de acurácia na base completa
   (test-miguel-1, com o baseline em 0,269) para 0,44 aqui, com o baseline em
   0,295. Acurácia balanceada de 0,26 para 0,476. Top-3 de 0,72 para 0,90. Era
   o esperado, e não é uma descoberta: é a regra injetada reaparecendo na saída.
2. **A tabela de consulta de 5 linhas empata ou ganha do Random Forest.** 0,447
   de acurácia contra 0,443 e 0,416 das duas florestas, e top-3 0,925 contra
   0,896 e 0,903. O RF só leva na acurácia balanceada (0,476 contra 0,411),
   porque ele distribui erro entre as classes raras e a tabela não. **Em acerto
   bruto e em ranking de 3, o modelo não acrescenta nada a uma tabela de
   consulta.** Esse é o achado honesto desta rodada, e era exatamente o que a
   nota de metodologia de 26/11 previu.
3. **Tirar as features quase não muda nada.** `só rosto_top1` faz 0,461 de
   acurácia balanceada contra 0,476 de `features + rosto_top1` — diferença menor
   que o desvio entre folds (±0,028). O que o modelo usa é o formato de rosto;
   as 29 medidas faciais, dado o rosto, agregam ruído. A importância confirma:
   as 5 colunas de `rosto_top1` somam **0,432 de 1,000**, e as quatro primeiras
   posições do ranking de importância são todas delas.
4. **`só features` também sobe (0,441 balanceada), e isso não é evidência.** As
   29 features são a **entrada** do classificador que gerou `rosto_top1`, e
   `rosto_top1` é o que decidiu quais linhas ficaram. A floresta recupera o
   formato de rosto a partir das features e aplica a tabela. Não é sinal novo:
   é o mesmo sinal por um caminho mais longo.
5. **A classe `redondo` desaba: recall 0,06** (21 de 332 acertos). Ela nunca é a
   armação mais frequente de nenhum formato de rosto por margem confortável, e
   o modelo praticamente para de prevê-la. Ver `matriz-confusao.csv`.

## Comparabilidade

Nenhuma métrica desta rodada é comparável com as medidas na base completa. São
bases diferentes, com rótulo construído por critérios diferentes: aqui o rótulo
da armação já é em parte função do formato do rosto. A pergunta respondida é
"um modelo reproduz a tabela de visagismo a partir da geometria facial?" —
resposta: sim, e com a mesma eficácia de consultar a tabela diretamente. A
pergunta "as pessoas usam a armação que o visagismo recomenda?" não é tocada
aqui, e continua respondida pelos testes de permutação.

## Arquivos

| arquivo | o que é |
|---|---|
| `Resultado RF Base Visagismo.txt` | saída completa da execução |
| `metricas.csv` | a tabela acima, com os desvios |
| `tabela-rosto-x-armacao-na-base-limpa.csv` | a cruzada `rosto_top1` × `frame_shape` |
| `matriz-confusao.csv` | confusão fora-do-fold do RF regularizado em `features + rosto_top1` |
| `importancias.csv` | importância das 34 colunas, modelo reajustado em todas as linhas |
| `predicoes-fora-do-fold.csv` | 1177 linhas: arquivo, `model_id`, armação verdadeira, `rosto_top1`, armação prevista e se acertou |
| `resumo.json` | tudo em forma de dados, com a ressalva de comparabilidade |
