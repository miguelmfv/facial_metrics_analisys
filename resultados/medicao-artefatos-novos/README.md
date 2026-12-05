# medicao-artefatos-novos — 30/11/2026

Execução de **medição**, pedida pelo autor antes de trocar os artefatos
servidos em produção. Nada foi retreinado, nada foi commitado, nenhum `.joblib`
de produção foi tocado — `sha256-antes.txt` e `sha256-depois.txt` provam.

A análise completa, com as tabelas e o veredito, está em
`contexto/desenvolvimento/25-medicoes-artefatos-novos.md`.

## O resumo

**Pergunta do autor:** tirar o formato de rosto previsto da entrada do
classificador de armação piora, melhora ou empata?

**Resposta: empata.** Em 8 pares métrica × base, a diferença
`sem_rosto − com_rosto` é negativa ou nula em todos; em nenhum tirar o rosto
melhora. O tamanho do efeito fica entre 0,003 e 0,026, na ordem de grandeza do
desvio entre folds. O `0,426` contra `0,422` que motivou a pergunta é ruído: na
conta pareada a diferença muda de sinal entre os 4 folds.

O motivo de o efeito ser pequeno não é estatístico, é estrutural: as colunas
`p_rosto_*` são uma função determinística das mesmas 29 features que já estão
na entrada. A primeira etapa da cadeia não acrescenta informação à segunda —
só a reescreve.

**Medido também:** `modelo_formato_rosto_rotulagem_manual.joblib`, que nunca
tinha acurácia registrada. **0,570 ± 0,043** em 10 folds, contra 0,357 de
chutar a classe majoritária, 0,253 do sorteio por proporção e 0,213 do uniforme
— todos medidos nos mesmos folds. O artefato do disco foi conferido: 300 de 300
previsões idênticas a um reajuste com a mesma seed.

**Achado lateral:** 78 das 1177 linhas da base limpa são fotos em que o
classificador de rosto foi treinado (diferença máxima de 0,0 nas 29 features
entre as duas cópias). O controle sem essas linhas está aqui.

## Arquivos

| prefixo | conteúdo |
|---|---|
| `Resultado *.txt` | as seis saídas brutas, uma por execução |
| `pareado-base-completa-*` | diferenças fold a fold, 1177 linhas |
| `pareado-sem-contaminacao-*` | idem, 1099 linhas, sem as fotos do treino |
| `rosto-rotulagem-manual--*` | o artefato novo, 5 classes, 300 fotos |
| `rosto-controle-313-source-type--*` | o artefato antigo, 4 classes, 313 fotos |
| `rosto-controle-300-source-type--*` | as mesmas 300 fotos com o rótulo antigo |
| `rosto-kappa-comparavel.csv` | kappa de Cohen das três rodadas de rosto |
| `metricas-artefato-base-limpa.csv` | os 4 conjuntos × 5 estimadores |

Os `--predicoes-fora-do-fold.csv` trazem uma linha por foto, com o verdadeiro,
o previsto e se acertou — cada uma prevista pelo modelo que não a viu no treino.
