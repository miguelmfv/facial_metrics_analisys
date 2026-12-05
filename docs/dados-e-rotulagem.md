# Os dados e como o rótulo foi atribuído

Esta é a parte frágil de qualquer trabalho de classificação, e por isso a mais
documentada aqui: **de onde vêm as fotografias, e quem decidiu o formato de cada
rosto.**

- [Os arquivos de entrada](#os-arquivos-de-entrada)
- [O problema do rótulo herdado](#o-problema-do-rótulo-herdado)
- [A esteira de rotulagem, em cinco etapas](#a-esteira-de-rotulagem-em-cinco-etapas)
- [A regra preliminar](#a-regra-preliminar)
- [A rotulagem humana](#a-rotulagem-humana)
- [O que ficou de fora](#o-que-ficou-de-fora)
- [A base de armações](#a-base-de-armações)
- [O risco de ancoragem, dito em voz alta](#o-risco-de-ancoragem-dito-em-voz-alta)

Voltar ao [README](../README.md) · vizinho: [treino e medição](treino-e-medicao.md)

---

## Os arquivos de entrada

Em `arquivos_csv/`. Uma linha por fotografia, com as coordenadas dos pontos do
rosto já detectados — **nenhuma imagem é processada neste repositório**.

| Arquivo | Linhas | O que é |
|---|---|---|
| `faces-formato-rosto-classificado.csv` | 313 | as fotografias de rosto com rótulo de formato herdado do dataset |
| `faces-rotulagem-manual.csv` | 300 | as mesmas, com o rótulo **revisado à mão**. É o CSV de treino |
| `faces-teste-supervisionado-formato-rosto.csv` | 78 | o conjunto de conferência usado nos testes automatizados |
| `faces-frame-form-frame-id.csv` | 2.832 | a base de armações, com o formato da armação |
| `faces-frame-type-frame-id.csv` | 2.832 | a mesma base, com o tipo da armação |
| `faces-nao-classificado.csv` | 7.416 | rostos sem rótulo, não usados no treino |

---

## O problema do rótulo herdado

O dataset original de rostos vem organizado em diretórios, um por formato:
`face shape detector/diamante/`, `face shape detector/oval/`, e assim por
diante. O caminho do arquivo era, portanto, o rótulo — a coluna `source_type`.

Isso tem dois defeitos, e o segundo é fatal.

**Primeiro, o vocabulário não fecha.** O dataset usa quatro pastas (diamante,
oval, quadrado, redondo). A literatura de visagismo descreve sete formatos, e
nenhuma das pastas corresponde a coração ou triângulo.

**Segundo, ninguém sabe quem rotulou, nem como.** É um dataset público sem
documentação de procedimento. E quando as fotografias foram olhadas uma a uma,
o rótulo da pasta coincidiu com o julgamento do autor em **137 das 313** — menos
da metade. A medida formal dessa discordância está em
`resultados/comparacao/`.

Treinar um classificador para reproduzir um rótulo em que não se confia produz
um modelo que acerta o rótulo e erra o mundo. Daí a decisão de refazer a
rotulagem.

---

## A esteira de rotulagem, em cinco etapas

Cada script consome a saída do anterior.

```
pipeline_fi.py          ──▶  rostos separados por faixa de índice facial
        │                    (resultados/fi/)
        ▼
pipeline_rotulagem.py   ──▶  rótulo preliminar por regra determinística
        │                    (resultados/rotulagem/)
        ▼
exportar_label_studio.py ─▶  tasks.json, com a pré-anotação embutida
        │                    (resultados/label-studio/)
        ▼
   [ Label Studio ]      ──▶  julgamento humano, foto por foto
        │                    (export JSON na raiz do repositório)
        ▼
importar_label_studio.py ─▶  rótulo validado, descartados, um CSV por classe
        │                    (resultados/validado/)
        ▼
preparar_csv_treino.py  ──▶  arquivos_csv/faces-rotulagem-manual.csv
```

A primeira etapa existe por um motivo de procedimento: a ordem dos arquivos é a
ordem dos diretórios, isto é, **agrupada por formato**. Rotular nessa ordem
significa ver dezenas de rostos do mesmo tipo em sequência, e o julgamento do
quadragésimo fica contaminado pelos trinta e nove anteriores. Separar por faixa
de índice facial embaralha isso de maneira controlada e reproduzível.

---

## A regra preliminar

`pipeline_rotulagem.py` calcula um rótulo **por regra escrita, não por modelo**.
Cada um dos sete formatos recebe uma pontuação a partir de limiares sobre as
medidas faciais, e o formato de maior pontuação ganha.

A saída de cada rosto traz, além do rótulo:

| Campo | O que é |
|---|---|
| `rotulo_primario` | o formato de maior pontuação |
| `rotulo_secundario` | o segundo colocado |
| `confianca` | a pontuação do primeiro sobre a soma de todas |
| `margem` | $(p_1 - p_2)/p_1$ — o quanto o primeiro se destaca |
| `empate_no_topo` | 1 quando o primeiro e o segundo empataram |
| `desempate_suave` | a diferença na pontuação contínua, usada para desempatar |
| `score_*`, `suave_*` | a pontuação de cada formato, discreta e contínua |

Os empates são frequentes e estão **marcados em vez de resolvidos em silêncio**.
Isso é o que permite medir depois quais casos eram genuinamente ambíguos.

Com `--restringir`, a regra zera a pontuação dos formatos que a faixa de índice
facial não admite — uma trava de plausibilidade. As duas versões foram geradas:
`resultados/rotulagem/` e `resultados/rotulagem-restrito/`.

Essa regra **não é um resultado do trabalho**. Ela existe para ser a
pré-anotação da etapa seguinte, poupando o anotador de começar de uma tela
vazia em 313 fotografias.

---

## A rotulagem humana

As 313 fotografias foram revisadas uma a uma em **Label Studio**, com a
pré-anotação visível. O export fica versionado na raiz do repositório
(`project-2-at-2026-11-26-23-58-2d740acd.json`), e cada tarefa carrega:

| Campo | Para que serve |
|---|---|
| `rotulo_validado` | o rótulo final, o que importa |
| `qualidade` | marcas de problema: `pose ruim`, `cabelo cobre o contorno`, `descartar` |
| `lead_time` | segundos gastos naquela tarefa |
| `annotator` | identificador numérico do anotador |

Os dois últimos campos não são enfeite: são o que torna o risco de ancoragem
**mensurável** em vez de apenas reconhecido. Ver [a última seção](#o-risco-de-ancoragem-dito-em-voz-alta).

### A distribuição final

Dos 313 rostos rotulados, **300 entraram no treino**, em cinco classes:

| Classe | Exemplos |
|---|---|
| quadrado | 107 |
| oval | 60 |
| redondo | 54 |
| losango | 41 |
| coração | 38 |

O desbalanceamento é real e não foi corrigido por reamostragem. Ele é tratado
na validação, que é estratificada — cada partição mantém a proporção das
classes.

---

## O que ficou de fora

Treze fotografias, e os motivos estão registrados:

| Marca de qualidade | Quantas |
|---|---|
| `pose ruim` + `descartar` | 6 |
| *(sem marca registrada)* | 3 |
| `descartar` | 2 |
| `pose ruim` + `cabelo cobre o contorno` + `descartar` | 1 |
| `pose ruim` | 1 |

Pose ruim aparece, portanto, em oito das treze — é de longe o motivo
dominante, e faz sentido: o cálculo das medidas supõe o rosto de frente, e a
correção de inclinação resolve rotação no plano, não rosto virado de lado.

Entre as descartadas estão as quatro que o anotador marcou como
**`indefinido`** — rostos que ele não conseguiu classificar — e as três únicas
marcadas como **`alongado`**. As três de alongado saíram por motivo estatístico
e não de qualidade: três exemplos não sustentam uma classe numa validação
cruzada de dez partições, porque haveria partições sem nenhum exemplo dela.

Essa é a razão de o trabalho ter cinco classes de rosto e não sete: coração e
losango ficaram, triângulo nunca apareceu no dataset, e alongado apareceu três
vezes.

A lista completa, com todas as colunas, está em
`resultados/validado/faces-descartados.csv`. Descartar e **registrar o
descarte** é diferente de descartar: a segunda parte é o que permite a alguém
conferir se o critério foi consistente.

---

## A base de armações

Outra base, outra procedência, e isso precisa ficar claro: **as armações não
têm nada a ver com as 313 fotografias de rosto.**

São 2.832 linhas de fotografias de óculos, agrupadas em produtos pelo
`frame_id`. O **rótulo de formato da armação foi atribuído à mão pelo autor,
produto por produto**, em sete classes. Não vem do dataset.

Dessas sete, duas saíram da análise — gatinho e coração — por critério
taxonômico: não são formatos geométricos de lente comparáveis aos outros cinco,
e a decisão não foi por contagem de produtos (o aviador, que ficou, tem menos
produtos que o gatinho, que saiu).

A base passa ainda por uma filtragem antes do treino, descrita em
[`treino-e-medicao.md`](treino-e-medicao.md#a-filtragem-por-visagismo).

---

## O risco de ancoragem, dito em voz alta

**Um anotador só, que é o autor do trabalho, vendo a pré-anotação da regra na
tela.** Isso é o cenário clássico de ancoragem: a tendência de aceitar a
sugestão apresentada em vez de julgar de novo.

A alternativa correta seria dois ou três anotadores independentes, sem
pré-anotação, com medida de concordância entre eles. Não havia como fazer isso
no escopo deste trabalho, e fingir que o problema não existe seria pior que
admiti-lo.

O que foi feito, então, foi **instrumentar o risco**: o `lead_time` de cada
tarefa e o registro de se a pré-anotação foi mantida ou alterada estão no export
versionado. Com esses dois campos é possível calcular quantas decisões foram
rápidas o bastante para serem provavelmente automáticas, e quantas vezes o
anotador discordou da sugestão — que é um limite superior para o quanto ele
estava realmente olhando. Essas medidas estão relatadas na monografia.

É uma limitação medida, e não uma limitação escondida. A diferença entre as duas
coisas é o que permite a alguém decidir quanto peso dar ao resultado.
