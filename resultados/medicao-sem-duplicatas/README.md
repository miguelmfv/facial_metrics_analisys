# medicao-sem-duplicatas — 03/12/2026

Reexecução da avaliação do classificador de formato de rosto **sem imagem
idêntica em treino e teste**, pedida pelo orientador (ponto 4 da revisão).

Análise completa em `contexto/desenvolvimento/30-reavaliacao-sem-imagens-duplicadas.md`.
Script: `facial_metrics_analisys/medir_rosto_sem_imagens_duplicadas.py`.
Nenhum artefato de `modelos/` foi gravado; nada em `legado/` nem o script
antigo foi alterado; nenhum commit.

## O resumo

Confirmados **9 pares** de imagem idêntica dentro das 300 faces (29 features
com diferença máxima **0,0**). 4 pares têm rótulo manual discordante, 5
concordante.

| rodada | n | acurácia | kappa |
|---|---|---|---|
| ANTES (o do artigo) | 300 | 0,5700 ± 0,0433 | 0,4452 |
| **sem duplicata: 1ª cópia** | **291** | **0,5595 ± 0,0832** | **0,4338** |
| sem duplicata: 2ª cópia | 291 | 0,5637 ± 0,1006 | 0,4349 |
| sem os 4 pares discordantes | 287 | 0,5717 ± 0,0787 | 0,4474 |
| 300 agrupadas por imagem | 300 | 0,5700 ± 0,0781 | 0,4450 |

**A conclusão se sustenta:** queda de 0,010 em acurácia e 0,011 em kappa, menor
que o desvio entre folds. **Mas o `± 0,043` do artigo não se reproduz** — as
quatro reexecuções dão 0,078 a 0,101, e isso não vem do vazamento, vem de a
partição original ter sido mais homogênea que a média.

O vazamento era real: **8 dos 9 pares** tiveram as duas cópias em folds
diferentes, afetando no máximo 16 de 300 linhas (5,33%). Dessas 16 o modelo
acertou 9 (0,5625), a mesma taxa do conjunto todo — com `min_samples_leaf=20`
nenhuma folha isola uma linha, então a cópia vista no treino não é memorizada.

A comparação de kappa entre as duas rotulagens sobrevive em todas as execuções:
**+0,125 a +0,174** (pasta → manual).

## Arquivos

| arquivo | o que é |
|---|---|
| `comparacao-antes-x-depois.csv` | a tabela consolidada, rotulagem manual e rótulo de pasta |
| `pares-de-imagem-identica.csv` | os 9 pares, com rótulo e caminho das duas cópias |
| `pares-e-folds-na-medicao-antiga.csv` | em que fold cada cópia caiu na medição do artigo, e se o modelo acertou |
| `Resultado -- *.txt` | as 7 saídas brutas |
| `<estrategia>--<alvo>--*.csv` / `--resumo.json` | métricas, matriz, predições fora do fold e procedência de cada rodada |
