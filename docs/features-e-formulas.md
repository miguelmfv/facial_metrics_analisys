# As 29 medidas faciais, uma a uma

Tudo o que os classificadores veem está aqui. Nenhuma imagem entra no modelo:
entram estas 29 proporções, calculadas em
`src/vizo_rosto/features_faciais.py` a partir das coordenadas dos pontos do
rosto.

- [Antes das medidas: duas correções](#antes-das-medidas-duas-correções)
- [As quatro funções de base](#as-quatro-funções-de-base)
- [Família 1 — razão global](#família-1--razão-global-1-medida)
- [Família 2 — posições verticais](#família-2--posições-verticais-4-medidas)
- [Família 3 — terços do rosto](#família-3--terços-do-rosto-4-medidas)
- [Família 4 — larguras](#família-4--larguras-7-medidas)
- [Família 5 — razões entre larguras](#família-5--razões-entre-larguras-5-medidas)
- [Família 6 — ângulos](#família-6--ângulos-5-medidas)
- [Família 7 — forma do contorno](#família-7--forma-do-contorno-3-medidas)
- [A ordem importa](#a-ordem-importa)

Voltar ao [README](../README.md) · vizinho: [o índice facial](indice-facial.md)

---

## Antes das medidas: duas correções

### 1. Endireitar o rosto

Se a pessoa inclinou a cabeça, a linha dos olhos não está horizontal, e toda
"largura" medida na horizontal fica errada. Então, antes de qualquer medida, os
pontos são rotacionados.

O ângulo de inclinação vem da linha entre os centros dos dois olhos:

$$\theta = \operatorname{atan2}\big(y_{le} - y_{re},\; x_{le} - x_{re}\big)$$

e todos os pontos passam pela rotação inversa, em torno do ponto médio dos
olhos:

$$P' = (P - C)\,R^\top, \qquad R = \begin{pmatrix} \cos(-\theta) & -\sin(-\theta) \\ \sin(-\theta) & \cos(-\theta)\end{pmatrix}$$

Há um ajuste a mais, que parece detalhe e não é: se $|\theta| > \pi/2$, soma-se
ou subtrai-se $\pi$. Sem isso, um rosto cujos pontos de olho esquerdo e direito
venham em ordem invertida seria rotacionado de cabeça para baixo.

### 2. Normalizar pela escala

Nenhuma medida sai em pixels. Todas são divididas pela altura ou pela largura
do rosto:

$$H = y_{queixo} - y_{topo} \qquad W = x_{max} - x_{min}$$

É isso que torna comparável uma fotografia tirada a um braço de distância com
outra tirada a três metros.

---

## As quatro funções de base

| Função | O que faz |
|---|---|
| `pts(row, prefixo, n)` | lê `prefixo_x0, prefixo_y0 … prefixo_x(n-1)` do CSV e devolve uma matriz de pontos |
| `width_at(poly, y)` | a largura do contorno na altura `y` |
| `angle(a, b, c)` | o ângulo em `b`, em graus, formado por `a–b–c` |
| `extract(row)` | orquestra tudo e devolve o dicionário das 29 medidas |

A `width_at` merece explicação porque é usada sete vezes. Ela trata o contorno
do rosto como um **polígono fechado** e procura onde uma reta horizontal na
altura $y$ cruza esse polígono. Para cada aresta do polígono que atravessa
aquela altura, interpola o ponto de cruzamento:

$$x = x_1 + (y - y_1)\,\frac{x_2 - x_1}{y_2 - y_1}$$

A largura é a distância entre o cruzamento mais à esquerda e o mais à direita.
Se houver menos de dois cruzamentos, devolve `NaN` em vez de um número
inventado — e o `NaN` propaga, o que é o comportamento desejado: uma medida
impossível tem de aparecer como impossível.

Os pontos usados: 36 do contorno do rosto, 16 de cada olho, 5 de cada parte de
cada sobrancelha, 11 do lábio superior, 9 do inferior, 3 da base do nariz.

---

## Família 1 — razão global (1 medida)

| Medida | Fórmula |
|---|---|
| `h_w` | $H / W$ |

A proporção mais informativa do conjunto, e a única que uma pessoa estima a
olho: rosto comprido *versus* rosto largo.

---

## Família 2 — posições verticais (4 medidas)

Onde cada referência anatômica está, como fração da altura do rosto. **0 é o
topo da cabeça, 1 é o queixo.**

$$\operatorname{pos}(y) = \frac{y - y_{topo}}{H}$$

| Medida | Referência |
|---|---|
| `pos_sobrancelha` | altura média da base das duas sobrancelhas |
| `pos_olho` | altura média dos pontos dos dois olhos |
| `pos_nariz` | altura média da base do nariz |
| `pos_boca` | centro da boca, entre o topo do lábio superior e a base do inferior |

---

## Família 3 — terços do rosto (4 medidas)

A divisão em terços é um cânone clássico de proporção facial: num rosto
"ideal", testa, meio e parte inferior ocupariam um terço cada.

| Medida | Fórmula |
|---|---|
| `terco_testa` | $\operatorname{pos}(y_{sobrancelha})$ |
| `terco_meio` | $\operatorname{pos}(y_{nariz}) - \operatorname{pos}(y_{sobrancelha})$ |
| `terco_baixo` | $1 - \operatorname{pos}(y_{nariz})$ |
| `boca_queixo` | $(y_{queixo} - y_{labio\,inferior}) / H$ |

Os três primeiros somam exatamente 1, por construção. Isso significa que são
**linearmente dependentes**: dois determinam o terceiro. Mantê-los todos é
redundância deliberada — a Random Forest não se incomoda com colinearidade, e
cada um aparece em lugares diferentes da árvore.

---

## Família 4 — larguras (7 medidas)

A largura do contorno em sete alturas, todas divididas por $W$.

| Medida | Em que altura |
|---|---|
| `larg_testa_sobr` | meio da testa — entre o topo e a sobrancelha |
| `larg_sobrancelha` | na altura da sobrancelha |
| `larg_olho` | na altura dos olhos — aproximadamente as maçãs do rosto |
| `larg_nariz` | na base do nariz |
| `larg_boca` | no centro da boca |
| `larg_mandibula` | entre a boca e o queixo |
| `larg_queixo` | a 8% da altura acima do queixo |

Exemplo, a largura na altura dos olhos:

$$\texttt{larg\_olho} = \frac{\operatorname{width\_at}(contorno,\; y_{olho})}{W}$$

Essas sete alturas são **referências anatômicas**, e não um perfil regular. O
código traz comentado um perfil de largura a cada 5% da altura — foi testado e
descartado: acrescenta dezessete colunas correlacionadas entre si para 300
exemplos, o que é o caminho mais curto para um modelo que decora.

---

## Família 5 — razões entre larguras (5 medidas)

Aqui está o que distingue os formatos de rosto entre si. Um rosto triangular e
um quadrado podem ter o mesmo `h_w`; o que os separa é a relação entre testa,
maçãs e mandíbula.

| Medida | Fórmula | O que indica quando é alto |
|---|---|---|
| `testa_maca` | $\texttt{larg\_sobrancelha} / \texttt{larg\_olho}$ | testa larga em relação às maçãs |
| `mandib_maca` | $\texttt{larg\_mandibula} / \texttt{larg\_olho}$ | mandíbula marcada |
| `mandib_testa` | $\texttt{larg\_mandibula} / \texttt{larg\_sobrancelha}$ | rosto que alarga para baixo |
| `queixo_mandib` | $\texttt{larg\_queixo} / \texttt{larg\_mandibula}$ | queixo quadrado, não pontudo |
| `maca_vs_max` | $\texttt{larg\_olho}$ | largura das maçãs em relação à largura máxima |

`maca_vs_max` é literalmente uma cópia de `larg_olho`, com outro nome — já está
em relação a $W$. Fica como está porque remover uma coluna de um vetor de
entrada obriga a retreinar e a renumerar tudo, e o ganho seria zero.

---

## Família 6 — ângulos (5 medidas)

O quanto o queixo é pontudo e o quanto a mandíbula é angulosa, em graus. Todos
vêm da mesma função:

$$\operatorname{angle}(A,B,C) = \arccos\left(\frac{(A-B)\cdot(C-B)}{|A-B|\,|C-B|}\right)$$

Os índices são posições no contorno de 36 pontos, em que $P_{18}$ é o queixo.

| Medida | Pontos | Leitura |
|---|---|---|
| `ang_queixo` | $P_{14}, P_{18}, P_{22}$ | ângulo do queixo, vizinhança estreita |
| `ang_queixo_largo` | $P_{12}, P_{18}, P_{24}$ | o mesmo, vizinhança larga — menos sensível a ruído de um ponto |
| `ang_mand_dir` | $P_{9}, P_{13}, P_{18}$ | ângulo da mandíbula direita |
| `ang_mand_esq` | $P_{27}, P_{23}, P_{18}$ | ângulo da mandíbula esquerda |
| `ang_mand` | média das duas | a assimetria é ruído de detecção, não traço do rosto |

Os dois ângulos de queixo existem em duas aberturas porque a detecção de um
ponto isolado erra. Com vizinhança larga, um ponto deslocado move o ângulo
muito menos.

O denominador leva $+10^{-9}$, para dois pontos coincidentes não dividirem por
zero, e o argumento do $\arccos$ é limitado a $[-1, 1]$, porque erro de
ponto flutuante produz $1{,}0000000002$ e o $\arccos$ devolveria `NaN`.

---

## Família 7 — forma do contorno (3 medidas)

As três últimas olham o contorno inteiro, e não pares de pontos.

A área do polígono vem da **fórmula do laço de sapato**:

$$A = \frac{1}{2}\left|\sum_{i} \big(x_i\,y_{i-1} - y_i\,x_{i-1}\big)\right|$$

e o perímetro é a soma das arestas:

$$P = \sum_i \big|P_i - P_{i-1}\big|$$

| Medida | Fórmula | Como ler |
|---|---|---|
| `area_ret` | $A / (W \cdot H)$ | elipse $\approx 0{,}785$; retângulo $= 1{,}0$ |
| `circularidade` | $4\pi A / P^2$ | círculo perfeito $= 1$; cai conforme o contorno fica irregular |
| `olhos_larg` | $\lvert C_{le} - C_{re}\rvert / W$ | o quanto os olhos são afastados, em relação à largura do rosto |

As duas primeiras são as medidas de "quadratice" do rosto, e são as que mais se
aproximam de capturar o que uma pessoa chama de rosto quadrado — algo que
nenhuma razão entre duas larguras descreve bem.

`olhos_larg` é a distância entre os centros dos olhos. É a última medida
produzida, a que fecha o vetor de entrada.

---

## A ordem importa

As 29 medidas saem num dicionário Python, e **a ordem de inserção é a ordem das
colunas que o modelo espera**. O artefato grava a lista de nomes, e o carregador
confere nome por nome, na ordem.

A primeira coluna é `h_w` e a última é `olhos_larg`; há um teste que afirma
exatamente isso. Acrescentar uma medida no meio de `extract()` muda o
significado de todas as colunas seguintes para um artefato já treinado — por
isso a conferência existe, e por isso ela recusa em vez de reordenar.
