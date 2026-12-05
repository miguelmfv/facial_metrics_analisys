# O artefato de armação treinado na base limpa por visagismo

Gerado em 29/11/2026 a pedido do autor, a partir do que o `test-miguel-2`
mediu. Este documento diz **onde estão os arquivos** e **o que precisa mudar**
no backend e no pipeline de produção para servi-los.

Script que os produz, de bancada, na raiz deste repositório:
`treinar_modelo_armacao_base_limpa.py`.

```bash
# o artefato que o pipeline atual serve hoje
.venv/Scripts/python treinar_modelo_armacao_base_limpa.py --conjunto features+probs_rosto

# o que mediu um pouco melhor, e exige mudança no pacote
.venv/Scripts/python treinar_modelo_armacao_base_limpa.py --conjunto features+rosto_onehot
```

---

## 1. Os arquivos

| arquivo | conjunto de entrada | serve hoje? |
|---|---|---|
| `modelos/modelo_formato_armacao_base_limpa.joblib` (4,6 MiB) | `features+probs_rosto` — as 29 features + as 5 probabilidades de rosto | **sim**, pelo caminho de produção, com uma ressalva de carga (§3.1) |
| `modelos/modelo_formato_armacao_base_limpa_onehot.joblib` (1,3 MiB) | `features+rosto_onehot` — as 29 features + o one-hot do top-1 | **não** — o pacote recusa na carga, de propósito (§4) |

Caminhos completos, para copiar:

```
C:\Users\migue\TCC\facial_metrics_analisys\modelos\modelo_formato_armacao_base_limpa.joblib
C:\Users\migue\TCC\facial_metrics_analisys\modelos\modelo_formato_armacao_base_limpa_onehot.joblib
```

Saídas da medição, em `resultados/test-miguel-2/`:
`metricas-artefato-base-limpa.csv`, `procedencia-artefato-base-limpa.json`,
`procedencia-artefato-base-limpa_onehot.json`, e os dois
`Resultado Artefato Base Limpa -- *.txt`.

### O que o artefato carrega dentro

`modelo`, `features` (na ordem do treino), `alvo`, `conjunto_entrada`,
`classes`, `metricas` (no formato que o pacote lê),
`metricas_todos_os_conjuntos` (a tabela inteira dos 4 conjuntos × 5
estimadores), `metrica_de_selecao`, `modelo_escolhido`, `motivo_da_escolha`,
`referencias_do_acaso`, `procedencia` e `ressalva`.

A `ressalva` existe para viajar com o arquivo: a base foi filtrada pela própria
tabela de visagismo, o rótulo da armação é em parte função do rosto previsto, e
nenhuma métrica daqui é comparável com as da base completa.

## 2. O que foi medido (4 folds agrupados por `model_id`, 1177 linhas, 186 modelos)

| conjunto | estimador | acurácia | acc. balanceada | top-3 |
|---|---|---|---|---|
| `features+probs_rosto` | **RF (sua config)** ← versionado | **0,422** | 0,446 | **0,889** |
| `features+probs_rosto` | RF (mais regularizada) | 0,410 | 0,464 | 0,875 |
| `features+rosto_onehot` | RF (sua config) | 0,443 | 0,463 | 0,896 |
| `features+rosto_onehot` | **RF (mais regularizada)** ← versionado no `_onehot` | 0,416 | 0,476 | **0,903** |
| `features` | RF (sua config) | 0,426 | 0,441 | 0,870 |
| `probs_rosto` | RF (sua config) | 0,396 | 0,428 | 0,881 |
| qualquer | chutar a classe majoritária | 0,295 | 0,200 | — |
| qualquer | **tabela de consulta de 5 linhas** | **0,447** | 0,411 | **0,925** |

Referências do acaso nesta base: uniforme 0,200 | por proporção 0,236 |
majoritária 0,295 | top-3 de uma lista fixa das 3 mais frequentes 0,791.

**A tabela de consulta de 5 linhas continua ganhando dos dois artefatos** em
acerto bruto e em top-3. Isso está impresso pelo script e gravado no arquivo.
Não impede o uso — é a decisão de projeto de ter um recomendador com
conhecimento especialista injetado —, mas é o achado que tem de acompanhar a
recomendação.

## 3. O que mudar no backend

### 3.1 O bloqueio real: `classes_esperadas`

`VIzo/backend/vizo_app/recommendationEngine.py:232-235` chama
`pacote.carregar` e `pacote.carregar_armacao` **com os defaults**. Os defaults
protegem contra carregar o artefato errado, e por isso recusam os dois modelos
novos:

| artefato | classes que ele prevê | o que o default espera | resultado |
|---|---|---|---|
| `modelo_formato_rosto_rotulagem_manual.joblib` | coracao, losango, oval, quadrado, redondo | diamante, oval, quadrado, redondo | **recusa** |
| `modelo_formato_armacao_base_limpa.joblib` | aviador, ovalado, quadrado, redondo, retangular | os 7 do catálogo | **recusa** |

Mensagem real da recusa do segundo, já verificada:

> O modelo em '…_base_limpa.joblib' prevê as classes ['aviador', 'ovalado',
> 'quadrado', 'redondo', 'retangular'], mas eram esperadas ['aviador',
> 'coracao', 'gatinho', 'ovalado', 'quadrado', 'redondo', 'retangular'].

Dois caminhos:

1. **recomendado** — atualizar as duas constantes do pacote para o vocabulário
   novo: `modelo.CLASSES_ESPERADAS` (5 formatos de rosto) e
   `modelo_armacao.CLASSES_ESPERADAS_ARMACAO` (as 5 que sobraram da limpeza). A
   guarda continua existindo e continua pegando o artefato trocado;
2. passar `classes_esperadas=None` nas duas chamadas do
   `recommendationEngine`. Funciona, é uma linha, e **desliga a proteção** — o
   dia em que alguém apontar a setting para o arquivo errado, o backend carrega
   sem reclamar.

### 3.2 Onde o arquivo mora na imagem

Os artefatos em produção ficam em `VIzo/backend/modelos/` (hoje
`modelo_formato_armacao.joblib` e `modelo_formato_rosto_sem_linhas_branco.joblib`)
e entram na imagem por cópia. Então:

1. copiar os dois `.joblib` novos para `VIzo/backend/modelos/`;
2. apontar as settings no `VIzo/.env` para os **caminhos dentro do contêiner**:

```
VIZO_ROSTO_MODELO_PATH=/usr/src/app/modelos/modelo_formato_rosto_rotulagem_manual.joblib
VIZO_ARMACAO_MODELO_PATH=/usr/src/app/modelos/modelo_formato_armacao_base_limpa.joblib
```

Hoje o `.env` tem só a primeira linha, apontando para o modelo antigo, e a
segunda **não existe** — é a pendência de implantação registrada em 22/11. As
duas são lidas em `core/settings.py:62-63`, e o engine exige **as duas
preenchidas**: com uma só, ele recusa com mensagem nominal.

3. reconstruir a imagem (as 4 dependências de ML já estão no `requirements.txt`).

### 3.3 O catálogo tem 7 formatos; o modelo novo ranqueia 5

A migration `0008_semear_formatos_de_armacao` semeia os 7 formatos. O artefato
da base limpa nunca responde `coracao` nem `gatinho` — essas duas classes
saíram na limpeza. Nada quebra: o ranking fica com 5 entradas e o contrato leva
as 3 primeiras (D-84). Mas vale a decisão de produto: **o catálogo passa a ter
dois formatos que o recomendador não consegue recomendar nunca**.

### 3.4 O aviso que vai para a tela muda — e precisa de uma decisão

`recomendacao.montar_aviso` monta o texto a partir das métricas do artefato.
Com o artefato novo ele passa a dizer (verificado, 646 caracteres):

> Recomendação gerada por dois classificadores em sequência… **Acurácia medida
> do classificador de armação: 0,42 contra 0,29** de simplesmente responder
> sempre o formato mais comum do catálogo. **O acerto dentro de uma lista de
> três formatos é 0,89, acima dos 0,79** de uma lista fixa das três armações
> mais frequentes… O experimento deste trabalho não encontrou relação
> estatisticamente detectável entre formato de rosto e formato de armação
> (teste de permutação, **p = 0,176**). Trate esta lista como sugestão, não
> como medida.

Três coisas aí, em ordem de gravidade:

1. **o `p = 0,176` está chumbado em `montar_aviso` e ficou velho.** Com o modelo
   de rosto da rotulagem manual, o p medido é 0,0016 (e 0,0026 / 0,0058 nos
   controles de contaminação). Se este artefato entrar em produção, o aviso
   afirma um número que o próprio trabalho já refez;
2. **o "acima dos 0,79" é verdadeiro nesta base e enganoso sem contexto.** Com o
   artefato anterior a mesma frase saía como "contra 0,69", porque o modelo
   perdia da lista fixa. A melhora vem de a base ter sido filtrada pela regra
   que o modelo tem de reproduzir — e `montar_aviso` não tem frase para isso.
   Acrescentar uma é mudança no pacote, não no backend;
3. os números subiram porque a base mudou, não porque a cadeia melhorou. Comparar
   0,42 com o 0,23 do artefato anterior **não é válido**: são bases diferentes.

### 3.5 O app ainda rotula 4 formatos de rosto

`VIzo/frontend-mobile/lib/shared/constants/formato_rotulos.dart` mapeia
diamante, oval, quadrado e redondo. Com o modelo de 5 classes, `losango` e
`coracao` chegam à tela crus, em minúscula e sem acento — e `losango` é o mesmo
formato que o app chama de "Diamante". Detalhado em
`contexto/07-texto-da-recomendacao-no-app.md` §5.2.

## 4. Se você preferir o artefato one-hot

Ele mede um pouco melhor (top-3 0,903 contra 0,889; acurácia balanceada 0,476
contra 0,446) e **não pode ser servido pelo pacote como está**. A recusa é
intencional:

> ModeloIncompativelError: O artefato declara o conjunto de entrada
> 'features+rosto_onehot', que não é um dos conhecidos: ['features',
> 'probs_rosto', 'features+probs_rosto'].

O motivo de a recusa existir: `modelo_armacao._montar_linha` preenche as
colunas de rosto com as **probabilidades** do classificador (máximo medido 0,70
nesta base, mediana 0,43). O artefato one-hot foi treinado com 1 e 0. Servir um
com o outro carrega, roda e responde pior do que foi medido, **sem erro
nenhum** — foi para evitar isso que as colunas one-hot se chamam `rosto_eh_*`
e não `p_rosto_*`.

Para servi-lo seria preciso, no pacote:

1. acrescentar `"features+rosto_onehot"` a `modelo_armacao.CONJUNTOS_ENTRADA`;
2. em `_montar_linha`, montar as colunas `rosto_eh_*` a partir do **argmax** da
   previsão de rosto (1 na classe vencedora, 0 nas outras), em vez das
   probabilidades;
3. estender os testes de `tests/test_modelo_armacao.py` para o conjunto novo,
   inclusive um que prove que probabilidade mole não entra nessa coluna.

Minha recomendação: **não vale**. A vantagem de 0,014 em top-3 é pouco maior
que o desvio entre folds (0,010), e as duas versões perdem da tabela de
consulta de 5 linhas. A regra de escolha do script já está escrita para preferir
o conjunto compatível quando a diferença fica dentro do ruído; aqui ela ficou
no limite, e por isso os dois arquivos existem e a decisão é sua.

## 5. Ordem sugerida

1. decidir §3.1 (constantes vs `classes_esperadas=None`);
2. copiar o `.joblib` para `VIzo/backend/modelos/` e preencher as duas settings;
3. reconstruir a imagem e conferir o log do engine, que imprime as classes dos
   dois modelos carregados;
4. **antes de mostrar a qualquer usuário**, resolver §3.4 — o p velho e a frase
   do "acima dos 0,79";
5. acrescentar `losango` e `coracao` ao mapa de rótulos do app (§3.5).
