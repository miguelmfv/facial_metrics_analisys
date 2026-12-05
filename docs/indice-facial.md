# O índice facial

O índice facial é a medida antropométrica clássica da proporção da face.
Existe desde o século XIX, é usada em antropologia física e odontologia, e tem
faixas de classificação consolidadas. Neste trabalho ele serve para **separar os
rostos em grupos antes da rotulagem**, não para classificar formato.

- [A fórmula](#a-fórmula)
- [As duas referências anatômicas](#as-duas-referências-anatômicas)
- [As faixas de Martin e Saller](#as-faixas-de-martin-e-saller)
- [As três fontes implementadas, e por que isso importa](#as-três-fontes-implementadas-e-por-que-isso-importa)
- [Para que ele é usado aqui](#para-que-ele-é-usado-aqui)
- [Rodando](#rodando)

Voltar ao [README](../README.md) · vizinho: [as 29 medidas](features-e-formulas.md)

---

## A fórmula

$$FI = \frac{\text{altura násio–gnátio}}{\text{largura bizigomática}} \times 100$$

Um índice de 100 significa que o rosto é tão alto quanto largo. Acima de 100, é
mais alto que largo.

Em `pipeline_fi.py`, na função `medidas_antropometricas`:

```python
y_nasio  = bridge[:, 1].min()        # topo da ponte nasal
y_gnatio = face[:, 1].max()          # ponto mais baixo do queixo
y_olho   = média das alturas dos pontos dos dois olhos

altura  = y_gnatio - y_nasio
largura = width_at(contorno, y_olho)
fi      = altura / largura * 100
```

Os pontos passam pela mesma correção de inclinação descrita em
[`features-e-formulas.md`](features-e-formulas.md#1-endireitar-o-rosto) antes de
qualquer medida.

---

## As duas referências anatômicas

**Násio** é o ponto na raiz do nariz, onde os ossos nasais encontram o frontal —
na prática, entre as sobrancelhas. Aqui é aproximado pelo ponto mais alto do
contorno da ponte nasal.

**Gnátio** é o ponto mais baixo da linha média do queixo. Aqui, o ponto de maior
$y$ do contorno do rosto.

**Largura bizigomática** é a distância entre os pontos mais laterais dos arcos
zigomáticos — as maçãs do rosto. Esses arcos são estruturas ósseas e os
landmarks não os marcam; a aproximação usada é a largura do contorno na **altura
média dos olhos**, que é onde os arcos passam.

Essas três aproximações são honestas, mas são aproximações: o índice calculado a
partir de landmarks de uma fotografia não é o índice medido com paquímetro num
crânio. A comparação com as faixas clássicas vale como agrupamento, não como
diagnóstico antropométrico.

---

## As faixas de Martin e Saller

Cinco classes, implementadas em `grupo_5()`:

| Faixa | Índice | Leitura |
|---|---|---|
| Hipereuriprósopo | < 80 | muito largo |
| Euriprósopo | 80 – 85 | largo |
| Mesoprósopo | 85 – 90 | médio |
| Leptoprósopo | 90 – 95 | alongado |
| Hiperleptoprósopo | ≥ 95 | muito alongado |

E um agrupamento em três, em `grupo_3()`, para quando cinco classes deixam
grupos pequenos demais:

| Faixa | Índice |
|---|---|
| `largo_curto` | < 85 |
| `medio` | 85 – 90 |
| `longo` | ≥ 90 |

Cada faixa carrega uma lista de **formatos plausíveis** — quais formatos de
rosto fazem sentido naquela proporção. Um rosto hiperleptoprósopo pode ser
alongado, oval ou losango, mas não redondo; um hipereuriprósopo pode ser
redondo, quadrado ou triângulo, mas não alongado.

Essa lista entra na rotulagem preliminar como **restrição opcional**: com
`--restringir`, a regra zera a pontuação dos formatos que a faixa não admite.
É uma trava de plausibilidade, e não a classificação em si.

Um índice que não é finito — divisão por largura zero, ou landmark ausente —
devolve `"indefinido"`, e não um palpite.

---

## As três fontes implementadas, e por que isso importa

O `pipeline_fi.py` aceita `--fonte-fi` com três valores, e **eles não dão o
mesmo número**:

| Valor | Como calcula | Observação |
|---|---|---|
| `antropometrico` | a fórmula acima, násio a gnátio | é a correta para comparar com Martin e Saller |
| `csv` | a coluna `height_to_width_ratio` do CSV, vezes 100 | usa o que o aplicativo calculou na captura |
| *(padrão)* | a medida `h_w`, vezes 100 | razão altura/largura do contorno inteiro |

A diferença entre a primeira e a terceira é a que confunde: **`h_w` mede do topo
da cabeça ao queixo**, e o índice facial clássico **mede da raiz do nariz ao
queixo**. A primeira distância é maior, então `h_w × 100` é sistematicamente
maior que o índice facial do mesmo rosto.

Consequência prática: aplicar as faixas de Martin e Saller a `h_w × 100` empurra
quase todos os rostos para as faixas alongadas. Os dois grupos existem no
repositório porque ambos foram rodados — `resultados/fi/` e
`resultados/fi-classico/` —, e a diferença entre eles é exatamente essa.

Se você for usar um só, use `--fonte-fi antropometrico`.

---

## Para que ele é usado aqui

Uma coisa, e não é classificar:

**Separar a fila de rotulagem.** As 313 fotografias foram rotuladas à mão, uma
por uma. Se a fila seguisse a ordem dos arquivos — que é a ordem dos diretórios
do dataset, isto é, agrupada por formato — o anotador veria dezenas de rostos
do mesmo tipo em sequência, e o julgamento do quadragésimo seria contaminado
pelos trinta e nove anteriores. Separar por faixa de índice facial embaralha
isso de maneira controlada.

O índice **não entra no vetor de entrada do classificador**. As 29 medidas não
o incluem. Ele é um instrumento do procedimento de rotulagem, e uma das
medições do trabalho compara explicitamente um protocolo com e sem ele entre as
colunas de entrada.

---

## Rodando

```bash
python pipeline_fi.py --csv arquivos_csv/faces-formato-rosto-classificado.csv \
                      --fonte-fi antropometrico \
                      --faixas 5 \
                      --saida resultados/fi \
                      --prefixo faces-fi
```

**Saída** em `resultados/fi/`:

| Arquivo | Conteúdo |
|---|---|
| `faces-fi.csv` | uma linha por rosto: referências, faixa, índice, formatos plausíveis, as medidas antropométricas e as 29 proporções |
| `faces-fi-<faixa>.csv` | o mesmo, separado por faixa |

As colunas vêm em ordem fixa: as de referência (caminho, nome do arquivo,
identificador), depois `grupo_fi`, `fi` e `formatos_provaveis`, depois as
medidas antropométricas, e por fim as 29 proporções. A ordem é estável para
que um `diff` entre duas execuções seja legível.
