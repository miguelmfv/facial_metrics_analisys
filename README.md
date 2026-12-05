# Análise facial — onde os classificadores do VIzo são treinados e medidos

Este repositório transforma **coordenadas de pontos do rosto** em um modelo que
responde duas perguntas: *qual é o formato deste rosto?* e *quais formatos de
armação de óculos combinam com ele?*

O produto final são dois arquivos `.joblib`, que o aplicativo **VIzo** — o
outro repositório deste trabalho — carrega e consulta. Aqui ficam o cálculo das medidas faciais, a
rotulagem, o treino, e — a parte que mais ocupa espaço — as medições que dizem
o quanto dá para confiar no resultado.

> **O resultado principal deste trabalho é negativo**, e isso é dito de frente
> em vez de escondido: não foi encontrada relação entre o formato de rosto
> previsto e o formato de armação que as pessoas de fato usam. Os números estão
> na monografia. Este README documenta **como** o sistema calcula, não quão bem
> ele acerta — um README que cita acurácia envelhece junto com a próxima rodada
> de treino.

---

## Sumário

| Capítulo | O que você encontra |
|---|---|
| [1. O que entra e o que sai](#1-o-que-entra-e-o-que-sai) | o caminho dos dados, em diagrama |
| [2. As medidas faciais e suas fórmulas](#2-as-medidas-faciais-e-suas-fórmulas) | as 29 proporções, uma fórmula por família |
| [3. O índice facial](#3-o-índice-facial) | a fórmula clássica e as faixas de Martin e Saller |
| [4. O que já foi feito](#4-o-que-já-foi-feito) | os processos realizados, em ordem |
| [5. O que você pode rodar](#5-o-que-você-pode-rodar) | os comandos e as saídas de cada um |
| [6. O pacote `vizo_rosto`](#6-o-pacote-vizo_rosto) | a biblioteca que o backend importa |
| [7. Testes](#7-testes) | como conferir que nada quebrou |
| [8. Limites](#8-limites) | o que não está resolvido |

**Documentação detalhada** (diretório [`docs/`](docs/)):

- [`docs/features-e-formulas.md`](docs/features-e-formulas.md) — as 29 medidas, todas, com a fórmula de cada uma.
- [`docs/indice-facial.md`](docs/indice-facial.md) — o índice facial, as três variantes implementadas e por que elas diferem.
- [`docs/dados-e-rotulagem.md`](docs/dados-e-rotulagem.md) — de onde vêm as fotografias e como o rótulo foi atribuído.
- [`docs/treino-e-medicao.md`](docs/treino-e-medicao.md) — o protocolo de validação e por que ele é o que é.
- [`docs/resultados.md`](docs/resultados.md) — o mapa dos quinze diretórios de saída.
- [`docs/contrato-backend.md`](docs/contrato-backend.md) — a fronteira com o Django.
- [`docs/artefato-armacao-base-limpa.md`](docs/artefato-armacao-base-limpa.md) — o registro do artefato servido.

---

## 1. O que entra e o que sai

```mermaid
flowchart TD
    A["CSV de landmarks<br/>coordenadas do contorno do rosto"] --> B["features_faciais.py<br/>29 proporções por rosto"]
    B --> C["pipeline_fi.py<br/>índice facial e faixas"]
    C --> D["pipeline_rotulagem.py<br/>rótulo preliminar por regra"]
    D --> E["Label Studio<br/>rotulagem humana, foto por foto"]
    E --> F["preparar_csv_treino.py<br/>CSV de treino"]
    F --> G["modelo de FORMATO DE ROSTO<br/>.joblib"]

    H["CSV da base de armações<br/>2.832 imagens, 7 formatos"] --> H2["exclusão de gatinho e coração<br/>2.550 imagens, 5 formatos"]
    H2 --> I["aplicar_rosto_na_base_armacoes.py<br/>aplica G e filtra por visagismo"]
    G --> I
    I --> J["base filtrada<br/>1.177 linhas, 186 produtos"]
    J --> K["modelo de FORMATO DE ARMAÇÃO<br/>.joblib"]

    G --> L["backend do VIzo"]
    K --> L

    style G fill:#dbeafe,stroke:#1e40af
    style K fill:#dbeafe,stroke:#1e40af
    style L fill:#dcfce7,stroke:#166534
```

**A entrada** são CSVs em `arquivos_csv/`, com uma linha por fotografia e as
coordenadas dos pontos do rosto já detectados. Nenhuma imagem é processada aqui
— a detecção facial aconteceu antes, e o que chega são números.

**A saída** são os dois `.joblib` em `modelos/`, mais os CSVs e relatórios de
`resultados/`.

---

## 2. As medidas faciais e suas fórmulas

Tudo começa em `src/vizo_rosto/features_faciais.py`, que recebe os pontos de um
rosto e devolve **29 proporções**. Duas decisões moldam todas elas.

**Primeiro, o rosto é endireitado.** Se a pessoa inclinou a cabeça, a linha dos
olhos não está horizontal, e qualquer "largura" medida fica errada. Então todos
os pontos são rotacionados até que a linha entre os centros dos olhos fique
horizontal:

$$\theta = \operatorname{atan2}(y_{olho\,esq} - y_{olho\,dir},\; x_{olho\,esq} - x_{olho\,dir})$$

**Segundo, tudo é proporção, nunca pixel.** Cada medida é dividida pela altura
$H$ ou pela largura $W$ do rosto. É isso que permite comparar uma foto tirada
de perto com uma tirada de longe.

$$H = y_{queixo} - y_{topo} \qquad W = x_{max} - x_{min}$$

### Uma fórmula por família

As 29 medidas se organizam em seis famílias. Um exemplo de cada:

**1. Razão global** — a proporção mais informativa de todas:

$$\texttt{h\_w} = \frac{H}{W}$$

**2. Posição vertical de uma referência** — onde está a boca, os olhos, o
nariz, expresso como fração da altura do rosto (0 no topo, 1 no queixo):

$$\texttt{pos\_boca} = \frac{y_{boca} - y_{topo}}{H}$$

**3. Largura numa altura** — a largura do contorno medida na altura de uma
referência anatômica. A largura na altura dos olhos é, aproximadamente, a
largura das maçãs do rosto:

$$\texttt{larg\_olho} = \frac{\text{largura}(y_{olho})}{W}$$

A função `width_at` faz isso cortando o polígono do contorno numa reta
horizontal e tomando a distância entre as interseções extremas.

**4. Razão entre duas larguras** — é aqui que mora a diferença entre um rosto
triangular e um rosto quadrado:

$$\texttt{mandib\_testa} = \frac{\texttt{larg\_mandibula}}{\texttt{larg\_sobrancelha}}$$

**5. Ângulo** — o quanto o queixo é pontudo ou largo, como o ângulo formado por
três pontos do contorno:

$$\texttt{ang\_queixo} = \arccos\left(\frac{\vec{v_1} \cdot \vec{v_2}}{|\vec{v_1}||\vec{v_2}|}\right), \quad \vec{v_1} = P_{14}-P_{18},\ \vec{v_2} = P_{22}-P_{18}$$

($P_{18}$ é o ponto do queixo, no meio do contorno de 36 pontos.)

**6. Forma do contorno inteiro** — o quanto o rosto se aproxima de um retângulo
ou de um círculo. A área do polígono vem da fórmula do laço de sapato, e a
circularidade compara área e perímetro:

$$\texttt{area\_ret} = \frac{A}{W \cdot H} \qquad \texttt{circularidade} = \frac{4\pi A}{P^2}$$

O `area_ret` é interpretável de cabeça: uma elipse perfeita dá $\approx 0{,}785$
e um retângulo dá $1{,}0$. A circularidade vale 1 no círculo perfeito e cai
conforme o contorno fica irregular.

**As 29 medidas, uma a uma, estão em
[`docs/features-e-formulas.md`](docs/features-e-formulas.md).**

---

## 3. O índice facial

O índice facial é a medida antropométrica clássica de proporção da face, e é
usado aqui para separar os rostos em faixas **antes** da rotulagem — para a
fila de fotografias não sair enviesada.

$$FI = \frac{\text{altura násio–gnátio}}{\text{largura bizigomática}} \times 100$$

Nas medidas deste repositório:

- **altura násio–gnátio** — da raiz do nariz (ponto mais alto da ponte nasal) ao
  ponto mais baixo do queixo;
- **largura bizigomática** — a largura do contorno na altura média dos olhos,
  que é a aproximação disponível para a distância entre os arcos zigomáticos.

As faixas são as de **Martin e Saller**, cinco classes:

| Faixa | Índice | Leitura |
|---|---|---|
| Hipereuriprósopo | < 80 | muito largo |
| Euriprósopo | 80 – 85 | largo |
| Mesoprósopo | 85 – 90 | médio |
| Leptoprósopo | 90 – 95 | alongado |
| Hiperleptoprósopo | ≥ 95 | muito alongado |

Há também um agrupamento em três faixas (largo/médio/longo), usado quando cinco
classes deixariam grupos pequenos demais.

O script aceita **três fontes** para o índice, e elas não dão o mesmo número:

| `--fonte-fi` | Como calcula |
|---|---|
| `antropometrico` | a fórmula acima, com násio e gnátio. É a correta |
| `csv` | usa a coluna `height_to_width_ratio` do CSV, vezes 100 |
| *(padrão)* | usa `h_w`, a razão altura/largura do contorno, vezes 100 |

A diferença importa: $h\_w$ mede do **topo da cabeça** ao queixo, e o índice
facial clássico mede da **raiz do nariz** ao queixo. São escalas distintas, e
aplicar as faixas de Martin e Saller à primeira é um erro fácil de cometer.
Detalhes em [`docs/indice-facial.md`](docs/indice-facial.md).

---

## 4. O que já foi feito

Em ordem, porque cada etapa consome a anterior:

1. **Extração das medidas.** As 29 proporções de cada rosto, a partir dos
   landmarks.
2. **Índice facial e faixas.** Os rostos separados em grupos antropométricos.
3. **Rotulagem preliminar por regra.** Um rótulo de formato calculado por
   pontuação determinística sobre as medidas — não um modelo, uma regra escrita.
4. **Rotulagem humana.** As 313 fotografias revisadas uma a uma em Label
   Studio, com a regra preliminar entrando como pré-anotação. Isso substituiu
   o rótulo que antes vinha do **nome do diretório** do dataset.
5. **Treino do classificador de formato de rosto.** Random Forest sobre as 29
   medidas, validação cruzada estratificada.
6. **Filtragem da base de armações por visagismo.** Das 2.832 imagens da base
   de armações saem duas classes por critério taxonômico (gatinho e coração),
   restando 2.550 em cinco formatos. O classificador de rosto é aplicado a
   elas, e mantêm-se apenas os pares rosto–armação que a tabela prescritiva
   considera compatíveis: **1.177 linhas em 186 produtos**, que é a base de
   treino do classificador de armação.
7. **Treino do classificador de formato de armação.** Sobre a base filtrada,
   com validação agrupada por produto.
8. **Medições e controles.** Comparação entre as rotulagens, reavaliação sem
   imagens duplicadas, comparação pareada com e sem o formato de rosto na
   entrada, e o controle de contaminação entre as duas bases.

O detalhe de cada etapa está em
[`docs/dados-e-rotulagem.md`](docs/dados-e-rotulagem.md) e
[`docs/treino-e-medicao.md`](docs/treino-e-medicao.md).

---

## 5. O que você pode rodar

### Preparando o ambiente

```bash
python -m venv .venv
.venv/Scripts/activate              # Windows;  Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

A versão de scikit-learn é fixada de propósito: os `.joblib` foram gravados
com a 1.9.1, e abrir um *pickle* em versão diferente emite aviso de
incompatibilidade.

### Os comandos, e o que cada um deixa em disco

Todos aceitam `--help`, e todos escrevem em `resultados/`.

#### Medidas e índice facial

```bash
python pipeline_fi.py --csv arquivos_csv/faces-formato-rosto-classificado.csv \
                      --fonte-fi antropometrico --faixas 5
```
**Saída:** `resultados/fi/` — um CSV com as 29 medidas, o índice facial, a
faixa e os formatos plausíveis daquela faixa, mais um CSV por faixa.

#### A esteira de rotulagem

```bash
python pipeline_rotulagem.py                 # rótulo preliminar por regra
python exportar_label_studio.py              # gera o tasks.json do Label Studio
python importar_label_studio.py --export project-2-at-....json
python preparar_csv_treino.py                # junta landmarks + rótulo validado
```
**Saídas:** `resultados/rotulagem/` (o preliminar e a distribuição),
`resultados/label-studio/tasks.json`, `resultados/validado/` (o CSV validado,
os descartados, e um CSV por classe).

#### Comparar as rotulagens

```bash
python comparar_rotulagens.py
```
**Saída:** `resultados/comparacao/` — as três atribuições confrontadas duas a
duas, com matriz de confusão e concordância, e um `resumo.json`.

#### Filtrar a base de armações

```bash
python aplicar_rosto_na_base_armacoes.py --criterio visagismo_compativel
```
**Saída:** `resultados/armacoes/` — a base com o formato de rosto previsto, a
marca de compatibilidade com o visagismo, o CSV filtrado, e um `resumo.json`
que registra quantas linhas e quantos produtos sobraram, por classe.

#### Treinar

```bash
python treinar_rf_base_visagismo.py          # compara conjuntos de entrada
python treinar_rf_so_features.py             # mede SEM o formato de rosto
python treinar_modelo_armacao_base_limpa.py  # versiona o artefato escolhido
```
**Saídas:** `resultados/test-miguel-2/` e `test-miguel-3/` com as grades de
resultados; e, do terceiro, o `.joblib` em `modelos/` — que grava as métricas
medidas **dentro do próprio artefato**, para o aviso ao usuário poder citar
número medido em vez de número escrito à mão no código.

#### Medir

```bash
python medir_modelo_rosto_rotulagem_manual.py   # os três artefatos de rosto, mesmo protocolo
python medir_rosto_sem_imagens_duplicadas.py    # sem imagem repetida entre treino e teste
python medir_pareado_sem_rosto.py               # comparação pareada, fold a fold
python medir_pareado_sem_rosto.py --sem-fotos-do-treino   # o controle de contaminação
```
**Saídas:** `resultados/medicao-artefatos-novos/`,
`resultados/medicao-sem-duplicatas/`,
`resultados/controle-sobreposicao-treino/`.

Nenhum desses quatro treina nem regrava artefato: só medem.

O mapa completo dos quinze diretórios de saída está em
[`docs/resultados.md`](docs/resultados.md).

---

## 6. O pacote `vizo_rosto`

Em `src/vizo_rosto/`. É a única parte deste repositório que roda **em
produção** — o backend do VIzo importa exatamente este pacote, e as duas cópias
são mantidas idênticas.

| Módulo | Papel |
|---|---|
| `features_faciais.py` | as 29 medidas, a partir dos pontos do rosto |
| `entrada.py` | valida e normaliza a medição que chega do aplicativo |
| `modelo.py` | carrega e consulta o classificador de formato de rosto |
| `modelo_armacao.py` | carrega e consulta o classificador de formato de armação |
| `recomendacao.py` | encadeia as duas etapas e emite o contrato para o backend |
| `visagismo.py` | a tabela prescritiva formato de rosto → formatos de armação |

Duas coisas valem saber antes de mexer:

**O carregamento recusa em vez de adivinhar.** As classes esperadas e as
colunas de entrada estão escritas no código e comparadas com o que o artefato
declara. Um artefato com classes diferentes **não carrega**. Isso é a trava que
impede um modelo novo de ser servido por um código que não o entende.

**`visagismo.py` é um rascunho não revisado pelo autor**, e o próprio arquivo
diz isso no topo. A tabela não entra na recomendação servida — ela foi usada
apenas para filtrar a base de treino do classificador de armação. Essa
distinção é metodológica e não de redação: a tabela é *prescritiva*, afirma o
que a literatura recomenda, e nada nela foi aprendido dos dados nem pode ser.

---

## 7. Testes

```bash
.venv/Scripts/python -m pytest
```

117 testes, sem rede e sem banco. Eles carregam os **mesmos artefatos que o
backend serve** e exercitam a cadeia completa sobre uma linha real de CSV. Um
artefato novo com classes diferentes derruba a suíte de propósito.

---

## 8. Limites

- **A tabela de visagismo não foi revisada**, e a base de treino do
  classificador de armação foi filtrada por ela. Isso injeta a regra
  prescritiva no conjunto de dados, o que precisa ser lido junto com qualquer
  resultado daquele classificador.
- **O rótulo de formato de armação foi atribuído à mão**, produto por produto,
  pelo autor. Não vem do dataset.
- **A rotulagem de rosto teve um único anotador**, o próprio autor, com a regra
  preliminar visível como pré-anotação. O risco de ancoragem é real e está
  medido: o export do Label Studio guarda, por tarefa, o tempo gasto e se a
  pré-anotação foi mantida.
- **O dataset original de rostos é de origem pública e qualidade desconhecida.**
  A rotulagem foi refeita exatamente porque o rótulo herdado do nome do
  diretório não era confiável.
- **Os `.joblib` de gerações anteriores continuam versionados.** São citados na
  monografia. Só dois são servidos, e estão nomeados em
  [`docs/artefato-armacao-base-limpa.md`](docs/artefato-armacao-base-limpa.md).
