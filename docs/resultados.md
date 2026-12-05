# O mapa de `resultados/`

Vinte e um diretórios, e sem um mapa é difícil saber qual arquivo responde a
qual pergunta. É isso que este capítulo é.

Todos os arquivos aqui são **saída de script**, nenhum foi editado à mão.
Reproduzi-los é rodar o comando indicado — as sementes são fixas, então os
números saem iguais.

- [A rotulagem](#a-rotulagem)
- [O índice facial](#o-índice-facial)
- [A base de armações](#a-base-de-armações)
- [Os treinos](#os-treinos)
- [As medições e os controles](#as-medições-e-os-controles)
- [A primeira rodada](#a-primeira-rodada)
- [Convenções](#convenções)

Voltar ao [README](../README.md) · vizinho: [treino e medição](treino-e-medicao.md)

---

## A rotulagem

| Diretório | Produzido por | Conteúdo |
|---|---|---|
| `rotulagem/` | `pipeline_rotulagem.py` | o rótulo preliminar por regra, a distribuição e um CSV por classe |
| `rotulagem-restrito/` | o mesmo, com `--restringir` | o mesmo, com a trava de plausibilidade da faixa de índice facial |
| `label-studio/` | `exportar_label_studio.py` | o `tasks.json` que alimentou a rotulagem humana |
| `validado/` | `importar_label_studio.py` | **o resultado da rotulagem humana**: `faces-validado.csv` com as 313, `faces-descartados.csv` com as 13 que saíram e o motivo, e um CSV por classe |
| `comparacao/` | `comparar_rotulagens.py` | as três atribuições confrontadas duas a duas, com matriz de confusão e `resumo.json` |

Para entender a rotulagem, comece por `validado/faces-descartados.csv`: treze
linhas com o motivo de cada exclusão. É o arquivo que mostra que o critério foi
aplicado e registrado.

O `comparacao/resumo.json` guarda, por execução, **a lista de colunas de
entrada usadas**. Isso parece burocracia e salvou o trabalho: foi o que
permitiu, meses depois, identificar de qual protocolo veio cada número
relatado.

---

## O índice facial

| Diretório | Produzido por | Conteúdo |
|---|---|---|
| `fi/` | `pipeline_fi.py` | os rostos com índice facial, faixa e formatos plausíveis |
| `fi-classico/` | o mesmo, com `--fonte-fi antropometrico` | o mesmo, com o índice calculado de násio a gnátio |

Os dois existem porque as duas fontes de índice **não dão o mesmo número**, e a
diferença está explicada em [`indice-facial.md`](indice-facial.md#as-três-fontes-implementadas-e-por-que-isso-importa).
O `fi-classico/` é o correto para comparar com as faixas de Martin e Saller.

---

## A base de armações

| Diretório | Produzido por | Conteúdo |
|---|---|---|
| `armacoes/` | `aplicar_rosto_na_base_armacoes.py` | a base com o formato de rosto previsto e a marca de compatibilidade com o visagismo |
| `test-miguel-1/` | o mesmo | o cruzamento rosto–armação e a base filtrada, que é a entrada dos treinos seguintes |

São 5 MB e 4,7 MB porque carregam as coordenadas de contorno de cada
fotografia, e não só o rótulo.

---

## Os treinos

| Diretório | Produzido por | Conteúdo |
|---|---|---|
| `test-miguel-2/` | `treinar_rf_base_visagismo.py` e `treinar_modelo_armacao_base_limpa.py` | a grade de quatro conjuntos de entrada por dois estimadores, e o registro do artefato versionado |
| `test-miguel-3/` | `treinar_rf_so_features.py` | a medição **sem** o formato de rosto na entrada |
| `curva-aprendizado/` | **script não versionado** — ver observação abaixo | acurácia por tamanho de treino e F1 por classe |

A curva de aprendizado responde a uma pergunta que sempre aparece na defesa:
*mais dados resolveriam?* Ela mostra o comportamento do indicador conforme o
treino cresce, e é com ela que se argumenta se o limite é de amostra ou de
método.

> **O script que gerou este diretório não está no repositório.** Os dois CSVs
> existem e são legíveis — `curva-aprendizado-rosto.csv`, com média e desvio de
> treino e teste por tamanho de amostra, e `f1-por-classe-300.csv` —, mas não há
> como reproduzi-los a partir daqui, e não há `resumo.json` declarando o
> protocolo. Qualquer número tirado deste diretório deve ser tratado como **não
> reproduzível** até o script ser reescrito e versionado.

---

## As medições e os controles

| Diretório | Produzido por | Responde a |
|---|---|---|
| `medicao-artefatos-novos/` | `medir_modelo_rosto_rotulagem_manual.py` e `medir_pareado_sem_rosto.py` | *a rotulagem nova mudou algo?* e *o formato de rosto contribui?* |
| `medicao-sem-duplicatas/` | `medir_rosto_sem_imagens_duplicadas.py` | *e se há imagem repetida entre treino e teste?* |
| `controle-sobreposicao-treino/` | `medir_pareado_sem_rosto.py --sem-fotos-do-treino` | *e se as duas bases se sobrepõem?* |

O `medicao-artefatos-novos/` é o diretório mais importante dos três, e tem 28
arquivos. Dois deles merecem atenção: `sha256-antes.txt` e
`sha256-depois.txt`. Eles registram o resumo criptográfico dos artefatos antes
e depois da execução de medição — a prova de que **medir não alterou o
artefato**. Um script de medição que regrava o modelo que está medindo é um erro
sutil e devastador, e esses dois arquivos são a conferência de que não
aconteceu.

O `controle-sobreposicao-treino/` tem 11 MB, o maior de todos, porque guarda as
bases encaixadas inteiras — com e sem as linhas descartadas — para que a
diferença seja conferível linha por linha, e não só pelo número final.

---

## A primeira rodada

| Diretório | O que é |
|---|---|
| `test-01/` a `test-06-comparar/` | as execuções da primeira rodada do trabalho |

Ficam porque são o histórico das decisões: `test-04-form` e
`test-05-form-no-eyes` são a primeira tentativa de medir o efeito de remover um
grupo de medidas da entrada. Não alimentam nada do que está em uso hoje.

---

## Convenções

Coisas que valem para todos os diretórios:

- **Um `README.md` dentro do diretório**, quando a execução tem alguma
  particularidade. Vale ler antes do CSV.
- **`resumo.json`**, quando há um, traz a configuração da execução: colunas de
  entrada, parâmetros do estimador, protocolo de validação. É por onde se
  descobre se dois números são comparáveis entre si — e, com frequência, eles
  **não** são, porque vieram de protocolos diferentes.
- **Ordem de coluna estável.** As saídas mantêm a mesma ordem de colunas entre
  execuções, de propósito, para que um `diff` seja legível.
- **Nada aqui é editado à mão.** Se um número de um arquivo destes aparece na
  monografia, ele saiu de uma execução que pode ser repetida.
