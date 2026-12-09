# BATIMETRIA DERIVADA DE SATÉLITE UTILIZANDO O MÉTODO DE STUMPF E O ALGORITMO RANDOM FOREST: ESTUDO DE CASO NO LAGO DO IA DA UFRRJ 

Repositório dos códigos em R utilizados no Trabalho de Conclusão de Curso de **Thiago Costa de Oliveira**, do curso de Engenharia de Agrimensura e Cartográfica da Universidade Federal Rural do Rio de Janeiro (UFRRJ), 2026.

- Orientadora: Prof.ª Dr.ª Alessandra Svonka Palmeiro
- Coorientadora: Prof.ª Dr.ª Priscila de Lima e Silva
- Área de estudo: Lago do Instituto de Agronomia (IA), campus Seropédica, RJ.

## Objetivo

Avaliar a estimativa de profundidades a partir de imagens Sentinel-2 e dados batimétricos de referência, considerando diferentes estratégias de associação entre as informações espectrais e batimétricas. Este repositório reúne as rotinas do Random Forest (RF) empregadas na pesquisa.

## Arquivos

| Arquivo | Finalidade |
| --- | --- |
| `01_random_forest_70_30.R` | Avaliação estatística do RF em dez repetições, com divisão de aproximadamente 70% dos dados para treinamento e 30% para validação; cálculo de métricas, importância relativa das variáveis e geração de gráficos. |
| `02_random_forest_75_25.R` | Predições fora do treinamento em quatro partições, com aproximadamente 75% dos dados para treinamento e 25% para predição em cada rodada, destinadas à geração dos Modelos Digitais de Profundidade (MDPs). |

## Ambiente computacional

Versões informadas no TCC: R 4.6.1 e RStudio 2026.08.2+200.

Pacotes necessários:

```r
install.packages(c("caret", "randomForest", "dplyr", "ggplot2"))
```

## Dados de entrada

Os scripts solicitam a seleção interativa de arquivos CSV por meio de `file.choose()`. Os dados devem ter cabeçalho, separador vírgula e valores numéricos com separador decimal ponto. As colunas utilizadas são:

| Coluna | Descrição |
| --- | --- |
| `ID` | Identificador da observação |
| `X`, `Y` | Coordenadas planimétricas |
| `Z` | Profundidade de referência (m) |
| `AZUL`, `VERDE`, `VERMELHO`, `NIR` | Reflectâncias das bandas espectrais |
| `NDTI` | Índice de Turbidez por Diferença Normalizada |
| `NDWI` | Índice de Água por Diferença Normalizada |

A profundidade (`Z`) é a variável resposta. As seis variáveis espectrais são as preditoras. O identificador e as coordenadas não são preditores. O segundo script cria `ID` se essa coluna estiver ausente.

### Estratégias avaliadas

| Teste | MDP estimado | Dados de entrada |
| --- | --- | --- |
| 1 | M₁ | Pontos batimétricos, área total |
| 2 | M₂ | Pontos batimétricos, exclusão da faixa marginal de 10 m |
| 3 | M₃ | Pixels derivados do MDP de referência (M₀), área total |
| 4 | M₄ | Pixels derivados de M₀, exclusão da faixa marginal de 10 m |

Os dados batimétricos originais, provenientes de Pedrote (2018), e as bases processadas não acompanham estes scripts.

## Execução

### 1. Avaliação estatística — 70/30

Abra `01_random_forest_70_30.R` no RStudio e execute o script, selecionando o CSV correspondente ao teste desejado. Repita para cada um dos quatro testes.

O script utiliza `createDataPartition()` para a divisão dos dados, dez repetições com sementes controladas, validação cruzada interna em cinco partições e seleção de `mtry` pela métrica MAE. Calcula R² (quadrado da correlação, conforme `caret::postResample()`), RMSE e MAE, além de uma medida robusta auxiliar. A importância das variáveis obtida por `varImp()` é normalizada para somar 100% em cada repetição.

Principais saídas:

- `RF_Resultados_10_Repeticoes.txt`
- `RF_Resumo_Metricas_10_Repeticoes.txt`
- `RF_Importancia_Todas_Repeticoes.txt`
- `RF_Importancia_Percentual_Media.txt`
- `RF_Importancia_Percentual_Media.png`
- `RF_Predicoes_Validacao_10_Repeticoes.txt`
- Dez gráficos de dispersão (`RF_Dispersao_Repeticao_*.png`).

**Atenção:** os nomes dos arquivos de saída são fixos. Defina um diretório de trabalho diferente para cada teste (ou copie os resultados antes de executar o próximo teste), para evitar sobrescrita.

### 2. Predições para geração dos MDPs — 75/25

Abra `02_random_forest_75_25.R` no RStudio. Na seção 2, selecione o par desejado:

```r
par_modelos <- "M1_M2"  # pontos batimétricos
# ou
par_modelos <- "M3_M4"  # pixels
```

Execute o script e selecione primeiro a base completa e depois a base com exclusão da faixa marginal. Repita para o outro par.

A base com buffer deve ser um subconjunto da base completa, identificado pelas coordenadas X e Y formatadas com três casas decimais. Coordenadas duplicadas nessa chave não são aceitas. As observações comuns recebem as mesmas partições nos modelos de cada par. Cada observação válida recebe uma predição na rodada em que não integra o conjunto de treinamento. A validação cruzada interna de cinco partições é realizada no conjunto de treinamento de cada rodada.

Para cada modelo são gerados:

- `<modelo>_RF_PREDICAO_4FOLD.csv`: coordenadas, profundidades de referência (`Z`), estimativas (`Z_RF`), diferenças auxiliares (`DIF_RF`), partições (`FOLD`) e variáveis espectrais.
- `<modelo>_RF_MODELOS_4FOLD.rds`: lista dos quatro modelos treinados.

## Etapas realizadas fora do R

Os CSVs de predições são utilizados no QGIS 3.28 para a espacialização e a geração dos MDPs por interpolação IDW, com potência 2 e resolução espacial de 10 m, conforme o TCC. O MDP de referência (M₀) é obtido a partir dos dados batimétricos.

Os mapas de diferença são calculados no QGIS pela expressão Dᵢ = Mᵢ − M₀. A coluna auxiliar `DIF_RF` do segundo script utiliza a convenção inversa (`Z - Z_RF`) para conferência das observações e não corresponde aos mapas de diferença entre superfícies interpoladas.

O processamento atmosférico foi realizado no ACOLITE (versão 20260421.0). O método de Stumpf não foi implementado em R e, portanto, não possui script neste repositório.

## Referência dos dados batimétricos

PEDROTE, Luis Felipe Fucolo. *Levantamento batimétrico do Lago do IA da Universidade Federal Rural do Rio de Janeiro – campus Seropédica*. 2018. 76 f. Trabalho de Conclusão de Curso (Graduação em Engenharia de Agrimensura e Cartográfica) – Departamento de Engenharia, Universidade Federal Rural do Rio de Janeiro, Seropédica, 2018.
