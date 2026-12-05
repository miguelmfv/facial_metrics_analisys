# test-miguel-1 — pipeline rosto → armação com 5 classes de rosto e 5 de armação

Execução de 26/11/2026, pedida pelo autor. É o **mesmo** script e a **mesma**
configuração do `test-02`, trocando só o modelo de formato de rosto. Isso não é
detalhe: é o que torna os dois comparáveis.

## Comandos exatos

```bash
# rodada principal (2000 permutações, 4 folds — igual ao test-02)
PYTHONPATH=src/vizo_rosto .venv/Scripts/python legado/pipeline_rosto_armacao.py \
    --csv arquivos_csv/faces-frame-type-frame-id.csv \
    --modelo-rosto modelos/modelo_formato_rosto_rotulagem_manual.joblib \
    --drop file_name --excluir coracao gatinho \
    --saida-csv "resultados/test-miguel-1/review_com_prob_rosto.csv" \
    --ignorar-checagem

# checagem de robustez (5000 permutações, 8 folds — igual ao test-03)
PYTHONPATH=src/vizo_rosto .venv/Scripts/python legado/pipeline_rosto_armacao.py \
    --csv arquivos_csv/faces-frame-type-frame-id.csv \
    --modelo-rosto modelos/modelo_formato_rosto_rotulagem_manual.joblib \
    --drop file_name --excluir coracao gatinho \
    --permutacoes 5000 --folds 8 \
    --saida-csv "resultados/test-miguel-1/review_com_prob_rosto--5000perm-8folds.csv" \
    --ignorar-checagem
```

`--ignorar-checagem` é obrigatório aqui: a trava de segurança do script
(`checar_modelo_rosto`) aborta quando o modelo de rosto tem uma classe chamada
`coracao`, porque `coracao` também é nome de formato de armação. O modelo novo
tem essa classe de rosto, então a trava dispara por homonímia, não por erro de
arquivo. Nada em `legado/` foi alterado.

## Arquivos

| arquivo | o que é |
|---|---|
| `review_com_prob_rosto.csv` | 2550 linhas × 41 colunas, `sep=';'`: `relative_path`, `file_name`, `pose_yaw`, `frame_shape` (formato da armação), `model_id` (`frame_id`), as 29 features, `p_rosto_*` das 5 classes, **`rosto_top1`** e `rosto_top2` |
| `review_com_prob_rosto--5000perm-8folds.csv` | mesma coisa pela rodada de robustez (as predições são idênticas; muda só o teste) |
| `Resultado Pipeline Rosto-Armacao 5x5.txt` | saída completa da rodada principal |
| `Resultado Pipeline Rosto-Armacao 5x5 -- 5000 perm 8 folds.txt` | saída completa da rodada de robustez |

## Dados

2550 de 2832 fotos (282 removidas: 48 de armação `coracao` e 234 de `gatinho`),
192 modelos de armação, 5 classes de armação — quadrado 686 (54 modelos),
retangular 638 (57), redondo 607 (47), ovalado 472 (32), aviador 147 (11).

Rosto previsto (top-1): coração 24,4% | quadrado 20,8% | losango 20,2% |
redondo 18,4% | oval 16,3%.

## O resultado, e a única coisa que mudou para produzi-lo

| | `test-02` | `test-miguel-1` |
|---|---|---|
| modelo de rosto | `modelo_formato_rosto_sem_linhas_branco.joblib` (4 classes, rótulo da pasta do dataset) | `modelo_formato_rosto_rotulagem_manual.joblib` (5 classes, rotulagem manual) |
| CSV, exclusões, features, folds, permutações | iguais | iguais |
| **p global (2000 perm)** | **0,3223** | **0,0010** |
| p global (5000 perm, 8 folds) | 0,3415 (`test-03`) | **0,0016** |

Colunas individuais na rodada nova (corte aproximado p < 0,01 para 5 testes):
`p_rosto_quadrado` 0,0012 | `p_rosto_coracao` 0,0032 | `p_rosto_oval` 0,137 |
`p_rosto_losango` 0,507 | `p_rosto_redondo` 0,739.

**Leitura:** com os rótulos rerrotulados à mão, a associação entre formato de
rosto e formato de armação usada passa a ser detectável. Com os rótulos da pasta
do dataset, não era. O passo 1 do orientador (rerrotular) teve efeito medido.

## As quatro ressalvas que precisam andar junto com esse p

1. **O efeito é pequeno.** A amplitude da probabilidade média entre as 5 classes
   de armação é 0,064 em `p_rosto_quadrado` e 0,055 em `p_rosto_coracao`. As
   outras três colunas ficam em 0,015–0,023, no nível do ruído. Significância
   com n = 2550 não é tamanho de efeito.
2. **Não há ganho preditivo nenhum.** `features + prob. rosto` empata com
   `so features` dentro do desvio dos folds (acc. balanceada 0,260 vs 0,260 na
   rodada de 8 folds), e o melhor conjunto chega a 0,272 de acurácia contra
   0,269 de chutar a classe majoritária — diferença menor que o desvio entre
   folds. Existe sinal estatístico e **não** existe recomendador melhor por
   causa dele. As duas afirmações são compatíveis e as duas têm de aparecer.
3. **A direção do sinal é CONTRÁRIA ao visagismo.** As armações `retangular`
   concentram a maior `p_rosto_quadrado` (0,245) e a menor `p_rosto_coracao`
   (0,142); `aviador` e `ovalado` invertem isso (0,180/0,187 de quadrado,
   0,193/0,196 de coração). Pelo top-1 é a mesma história: 25,5% dos rostos em
   armação retangular são quadrados, contra 18,2% em ovalada. Ou seja, quem tem
   rosto mais anguloso usa armação mais angulosa — **semelhança**, não o
   contraste que a tabela de visagismo prescreve. O dado detectável aponta no
   sentido oposto ao da regra que se queria injetar.
4. **Confusão de origem não está controlada.** O script embaralha o rótulo entre
   os 192 modelos de armação, o que resolve memorização do produto, mas não
   resolve que o dataset foi raspado por pasta de formato: fotos de classes
   diferentes podem vir de fontes, enquadramentos e iluminações diferentes, e
   isso desloca as probabilidades do classificador de rosto sem nenhuma relação
   com o rosto de quem usa. O aviso do próprio script de que **9 modelos
   aparecem em mais de uma classe de armação** é um sintoma dessa bagunça de
   origem. Enquanto isso não for controlado, o p mede "as classes de armação têm
   distribuições de probabilidade de rosto diferentes", não "as pessoas escolhem
   armação pelo rosto".

## O que este diretório não é

Não é a refutação do resultado negativo anterior, e não substitui o p = 0,176
do teste com 6 classes de armação. É um teste **diferente**: outro modelo de
rosto, outro conjunto de classes de armação (5, sem coração e sem gatinho).
Reportar os dois lado a lado, com a configuração de cada um à vista.
