# Treino e medição

Como os dois classificadores são treinados, e — a parte que custou mais
trabalho — **como são medidos sem que a medida minta.**

- [O estimador](#o-estimador)
- [Etapa 1: o classificador de formato de rosto](#etapa-1-o-classificador-de-formato-de-rosto)
- [A filtragem por visagismo](#a-filtragem-por-visagismo)
- [Etapa 2: o classificador de formato de armação](#etapa-2-o-classificador-de-formato-de-armação)
- [Os conjuntos de entrada](#os-conjuntos-de-entrada)
- [Os quatro controles](#os-quatro-controles)
- [O que o artefato grava dentro de si](#o-que-o-artefato-grava-dentro-de-si)

Voltar ao [README](../README.md) · vizinhos: [dados e rotulagem](dados-e-rotulagem.md) · [os resultados](resultados.md)

---

## O estimador

**Random Forest**, em todas as configurações. A escolha não é por desempenho e
sim por adequação ao problema:

- **São poucos exemplos.** 300 rostos e 186 produtos de armação. Qualquer coisa
  com muitos parâmetros decoraria.
- **As medidas são correlacionadas entre si.** Os três terços do rosto somam 1
  por construção; as larguras em alturas vizinhas andam juntas. Floresta lida
  com isso sem pré-processamento.
- **As importâncias são legíveis.** Dá para dizer *quais* medidas o modelo usou,
  e isso é exigência de um trabalho que precisa explicar o que fez.
- **Não precisa de normalização.** As medidas já são proporções.

A semente é fixada em **42** em toda parte. Duas execuções do mesmo script dão
o mesmo número — condição para um resultado ser conferível.

---

## Etapa 1: o classificador de formato de rosto

**Entrada:** as 29 medidas faciais.
**Saída:** uma das cinco classes, mais a distribuição de probabilidades.
**Validação:** `StratifiedGroupKFold`, 10 partições, **agrupadas por imagem**.

Estratificado porque as classes são desbalanceadas — 107 quadrados contra 38
corações. Sem estratificar, uma partição poderia ficar sem nenhum coração, e a
medida daquela partição não significaria nada.

Agrupado porque nove fotografias entraram duas vezes nas 300, coletadas em dois
diretórios de formato distintos. Agrupar pela identidade da imagem é o que
impede que as duas cópias de um mesmo par caiam uma no treino e outra no teste.

Os números publicados — 0,570 ± 0,078 de acurácia e kappa 0,445 — vêm dessa
execução agrupada:

```bash
python medir_rosto_sem_imagens_duplicadas.py --agrupado
```

A saída está em `resultados/medicao-sem-duplicatas/`, e o campo `validacao` do
`agrupado--rotulo-validado--resumo.json` registra o protocolo exato.

O script abaixo mede o mesmo artefato com `StratifiedKFold` simples, **sem
agrupar**, e serve de comparação — não é de onde saem os números publicados:

```bash
python medir_modelo_rosto_rotulagem_manual.py
```

Esse script mede **três artefatos no mesmo protocolo**: o da rotulagem
revisada, o anterior com 313 faces e rótulo de pasta, e um terceiro com as
mesmas 300 faces e rótulo de pasta. O último par é o que isola o efeito da
rotulagem: mesmas fotografias, mesmo estimador, mesmo protocolo — muda só quem
atribuiu o rótulo.

---

## A filtragem por visagismo

Entre as duas etapas há um passo que não é treino nem medição, e que muda o
significado de tudo que vem depois.

```bash
python aplicar_rosto_na_base_armacoes.py --criterio visagismo_compativel
```

O que ele faz:

1. aplica o classificador de rosto às imagens da base de armações;
2. cruza o formato de rosto previsto com a tabela prescritiva de
   `vizo_rosto.visagismo`;
3. **mantém apenas os pares rosto–armação que a tabela considera compatíveis.**

Há três critérios de rigor disponíveis; o usado é `visagismo_compativel`.

A cadeia de números tem três passos, e vale separá-los para que nenhum seja
atribuído ao passo errado:

| Passo | Linhas | Produtos | Classes de armação |
|---|---|---|---|
| base bruta | 2.832 | 208 | 7 |
| sem gatinho e coração (critério taxonômico) | 2.550 | — | 5 |
| **filtrada por visagismo** | **1.177** | **186** | 5 |

A exclusão de gatinho e coração é anterior e independente da filtragem: o
critério é taxonômico — não são formatos geométricos de lente comparáveis aos
outros cinco — e não por contagem de produtos. O aviador, que ficou, tem menos
produtos que o gatinho, que saiu.

A distribuição final das 1.177 linhas: retangular 347, redondo 332, quadrado
252, ovalado 157, aviador 89.

> **O que essa filtragem faz com a interpretação.** Ela injeta a regra
> prescritiva dentro do conjunto de dados. O classificador treinado depois
> aprende a prever o formato da armação **numa base onde os pares incompatíveis
> com o visagismo já foram removidos** — e isso tem de ser lido junto com
> qualquer número que ele produza. O próprio script diz isso no cabeçalho, e a
> `visagismo.py` avisa, na primeira linha, que é um rascunho não revisado pelo
> autor.

---

## Etapa 2: o classificador de formato de armação

**Entrada:** as 29 medidas, mais o formato de rosto da etapa 1.
**Saída:** as cinco classes de armação, em ranking.
**Validação:** `StratifiedGroupKFold`, 4 partições, **agrupadas por produto**.

O agrupamento é o ponto mais importante desta seção. A base tem várias
fotografias do mesmo produto de óculos. Numa validação comum, fotos do mesmo
produto cairiam no treino **e** no teste, e o modelo acertaria por reconhecer o
produto — não por ter aprendido relação alguma entre rosto e armação. A acurácia
subiria, e seria mentira.

`StratifiedGroupKFold` agrupado por `frame_id` garante que **todas as fotos de
um produto fiquem na mesma partição**. São 4 partições e não 10 porque, com 186
grupos e cinco classes, dez partições deixariam algumas sem exemplo de alguma
classe.

```bash
python treinar_rf_base_visagismo.py          # compara os conjuntos de entrada
python treinar_rf_so_features.py             # mede SEM o formato de rosto
python treinar_modelo_armacao_base_limpa.py  # versiona o artefato escolhido
```

O critério de escolha do artefato servido é **top-3**: o acerto considerado é o
formato correto estar entre os três primeiros do ranking. Isso é o que a
interface de fato mostra ao usuário, então é o que faz sentido otimizar.

---

## Os conjuntos de entrada

O classificador de armação foi medido com quatro conjuntos de entrada
diferentes, e a comparação entre eles é um resultado do trabalho:

| Conjunto | O que entra |
|---|---|
| `features` | só as 29 medidas; o formato de rosto não entra |
| `probs_rosto` | só a distribuição de probabilidades do rosto |
| `features+probs_rosto` | as 29 medidas mais a distribuição inteira |
| `features+rosto_onehot` | as 29 medidas mais o **vencedor** em indicador |

Os dois últimos diferem no que a etapa 1 entrega à etapa 2. O prefixo das
colunas é **deliberadamente diferente** — `p_rosto_` para a distribuição,
`rosto_eh_` para o indicador — porque com o mesmo nome o carregador aceitaria
um artefato treinado com um e lhe serviria o outro: a quantidade de colunas
bate, os nomes pareceriam certos, e o modelo recomendaria com base em números
que nunca viu. Com prefixos distintos, a carga **recusa**.

O artefato servido usa `features+rosto_onehot`.

---

## Os quatro controles

Estes quatro scripts não treinam nada. Existem porque cada um responde a uma
objeção específica que o trabalho precisava endereçar.

### 1. A rotulagem mudou algo?

```bash
python comparar_rotulagens.py
```

Confronta as três atribuições — pasta do dataset, regra preliminar, rotulagem
humana — duas a duas, com matriz de confusão e medida de concordância.
**Saída:** `resultados/comparacao/`, incluindo um `resumo.json` com as colunas
de entrada de cada execução, que é o que permite saber depois qual protocolo
produziu qual número.

### 2. E se houver imagem repetida?

```bash
python medir_rosto_sem_imagens_duplicadas.py
```

Nove fotografias entraram duas vezes entre as 300. O script refaz a avaliação
sem imagem idêntica em treino e teste. **Saída:**
`resultados/medicao-sem-duplicatas/`.

### 3. O formato de rosto contribui de verdade?

```bash
python medir_pareado_sem_rosto.py
```

Compara a entrada com e sem o formato de rosto, **partição por partição**.

Média mais desvio-padrão é a resposta errada para essa pergunta, e vale
entender por quê: os dois conjuntos são avaliados nas **mesmas** partições, e
boa parte do desvio entre partições vem de uma partição ser mais difícil que
outra **para os dois** — componente que se cancela quando se toma a diferença
pareada, e que infla o desvio quando se comparam duas médias independentes. A
conta pareada é mais sensível, e é a correta aqui.

### 4. E se as duas bases se sobrepõem?

```bash
python medir_pareado_sem_rosto.py --sem-fotos-do-treino
```

Algumas fotos da base de armações **são** fotos que treinaram o classificador de
rosto. Nessas linhas, a previsão de rosto é feita dentro da amostra, onde ela é
otimista. A flag descarta essas linhas e refaz a conta. **Saída:**
`resultados/controle-sobreposicao-treino/`.

A sobreposição é pequena, e o controle mostra que o resultado não depende dela —
mas o controle precisava existir, porque sem ele a objeção fica aberta.

---

## O que o artefato grava dentro de si

O `.joblib` não guarda só o estimador. Guarda também:

| Campo | Para que serve |
|---|---|
| `features` | a lista de colunas, **em ordem** |
| `classes` | as classes que o estimador conhece |
| `alvo` | o nome da coluna de rótulo, que identifica a procedência do rótulo |
| `conjunto_entrada` | qual dos quatro conjuntos foi usado |
| `procedencia` | o CSV de origem, quantas linhas, quantos grupos |
| `metricas_do_escolhido` | as métricas medidas antes de salvar |

As métricas vão dentro do arquivo por um motivo prático: o aviso que o
aplicativo mostra ao usuário precisa citar um número **medido**, e não um
número escrito à mão no código que ninguém atualiza quando o modelo muda.

E a lista de colunas e de classes está lá para que o carregador possa
**recusar**. O pacote `vizo_rosto` compara o que o artefato declara com o que o
código espera, e se divergir, não carrega. É por isso que trocar de artefato sem
atualizar o código falha alto, na partida, em vez de produzir recomendação
silenciosamente errada.
