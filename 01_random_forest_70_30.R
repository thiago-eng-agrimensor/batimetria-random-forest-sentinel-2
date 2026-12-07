# ==============================================================================
# RANDOM FOREST - BATIMETRIA DERIVADA DE SATÉLITE
# AVALIAÇÃO: 70% TREINAMENTO / 30% VALIDAÇÃO
# 10 REPETIÇÕES
#
# IMPORTÂNCIA DAS VARIÁVEIS NORMALIZADA PARA SOMAR 100%
# ==============================================================================


# ==============================================================================
# 0. LIMPEZA DO AMBIENTE
# ==============================================================================

rm(list = ls())


# ==============================================================================
# 1. PACOTES
# ==============================================================================

library(caret)
library(ggplot2)
library(dplyr)
library(randomForest)


# ==============================================================================
# 2. CONFIGURAÇÕES GERAIS
# ==============================================================================

# Número de repetições
nrep <- 10

# Semente inicial para garantir reprodutibilidade
set.seed(310)

# Gera uma semente diferente para cada repetição
vrandom <- sample(1:10000, nrep)


# ==============================================================================
# 3. LEITURA DOS DADOS
# ==============================================================================

cat("Selecione o arquivo CSV...\n")

dados <- read.csv(
  file.choose(),
  header = TRUE,
  sep = ","
)


# Padroniza nomes das colunas
colnames(dados) <- toupper(trimws(colnames(dados)))


# ==============================================================================
# 4. SELEÇÃO DAS COLUNAS
# ==============================================================================

colunas_interesse <- c(
  "ID",
  "X",
  "Y",
  "Z",
  "AZUL",
  "VERDE",
  "VERMELHO",
  "NIR",
  "NDTI",
  "NDWI"
)


dados <- dados %>%
  select(all_of(colunas_interesse))


# ==============================================================================
# 5. LIMPEZA DOS DADOS
# ==============================================================================

# Remove NA
dados <- dados %>%
  na.omit()


# Remove somente valores não finitos.
# Valores negativos de NDTI e NDWI são mantidos normalmente.

dados <- dados %>%
  filter(
    is.finite(Z),
    is.finite(AZUL),
    is.finite(VERDE),
    is.finite(VERMELHO),
    is.finite(NIR),
    is.finite(NDTI),
    is.finite(NDWI)
  )


cat(
  "\nNúmero total de observações utilizadas:",
  nrow(dados),
  "\n"
)


# Conferência
cat("\nValores não finitos restantes:\n")

print(
  sapply(
    dados[, c(
      "Z",
      "AZUL",
      "VERDE",
      "VERMELHO",
      "NIR",
      "NDTI",
      "NDWI"
    )],
    function(x) sum(!is.finite(x))
  )
)


# ==============================================================================
# 6. ESTRUTURAS PARA ARMAZENAR RESULTADOS
# ==============================================================================

# Métricas das 10 repetições
metricas <- data.frame(
  repeticao = integer(nrep),
  seed = integer(nrep),
  RMSE = numeric(nrep),
  MAE = numeric(nrep),
  R2 = numeric(nrep),
  Inc_Robust = numeric(nrep),
  mtry = numeric(nrep),
  n_treino = integer(nrep),
  n_validacao = integer(nrep)
)


# Importância das variáveis em todas as repetições
importancias_rep <- data.frame()


# Predições dos conjuntos de validação
predicoes_validacao <- data.frame()


# ==============================================================================
# 7. FUNÇÕES DE MÉTRICAS
# ==============================================================================

# MAE
fmae <- function(ypred, yobs) {
  
  mean(
    abs(ypred - yobs)
  )
  
}


# RMSE
frmse <- function(ypred, yobs) {
  
  sqrt(
    mean(
      (ypred - yobs)^2
    )
  )
  
}


# Medida robusta
finc_robust <- function(ypred, yobs) {
  
  residuos <- ypred - yobs
  
  ae <- mad(residuos)^2
  
  ae2 <- median(residuos)^2
  
  sqrt(
    ae + ae2
  )
  
}


# ==============================================================================
# 8. LOOP DAS 10 REPETIÇÕES
# ==============================================================================

for (i in 1:nrep) {
  
  
  cat("\n====================================================\n")
  
  cat(
    "REPETIÇÃO",
    i,
    "DE",
    nrep,
    "\n"
  )
  
  cat(
    "Semente:",
    vrandom[i],
    "\n"
  )
  
  cat("====================================================\n")
  
  
  # ============================================================================
  # 8.1 SEMENTE DA REPETIÇÃO
  # ============================================================================
  
  set.seed(
    vrandom[i]
  )
  
  
  # ============================================================================
  # 8.2 DIVISÃO ESTRATIFICADA
  # 70% TREINAMENTO / 30% VALIDAÇÃO
  # ============================================================================
  
  indices_treino <- createDataPartition(
    dados$Z,
    times = 1,
    p = 0.70,
    list = FALSE
  )
  
  
  treino <- dados[
    indices_treino,
  ]
  
  
  validacao <- dados[
    -indices_treino,
  ]
  
  
  cat(
    "\nTreinamento:",
    nrow(treino),
    "observações\n"
  )
  
  
  cat(
    "Validação:",
    nrow(validacao),
    "observações\n"
  )
  
  
  # ============================================================================
  # 8.3 VALIDAÇÃO CRUZADA INTERNA
  # 5 DOBRAS
  # ============================================================================
  
  ctrl <- trainControl(
    method = "cv",
    number = 5
  )
  
  
  # ============================================================================
  # 8.4 TREINAMENTO DO RANDOM FOREST
  # ============================================================================
  
  modelo_rf <- train(
    
    Z ~
      AZUL +
      VERDE +
      VERMELHO +
      NIR +
      NDTI +
      NDWI,
    
    data = treino,
    
    method = "rf",
    
    # MAE utilizado para selecionar o melhor ajuste
    metric = "MAE",
    
    # Testa automaticamente valores de mtry
    tuneLength = 2,
    
    trControl = ctrl
    
  )
  
  
  cat(
    "Melhor mtry:",
    modelo_rf$bestTune$mtry,
    "\n"
  )
  
  
  # ============================================================================
  # 8.5 PREDIÇÃO DOS 30% DE VALIDAÇÃO
  # ============================================================================
  
  pred <- predict(
    modelo_rf,
    newdata = validacao
  )
  
  
  validacao$PREDITO <- pred
  
  
  validacao$RESIDUO <-
    validacao$Z -
    validacao$PREDITO
  
  
  validacao$REPETICAO <- i
  
  
  validacao$SEED <-
    vrandom[i]
  
  
  # Guarda todas as predições
  predicoes_validacao <- bind_rows(
    predicoes_validacao,
    validacao
  )
  
  
  # ============================================================================
  # 8.6 CÁLCULO DAS MÉTRICAS
  # ============================================================================
  
  desempenho <- postResample(
    pred = pred,
    obs = validacao$Z
  )
  
  
  metricas$repeticao[i] <- i
  
  
  metricas$seed[i] <-
    vrandom[i]
  
  
  metricas$RMSE[i] <-
    frmse(
      validacao$PREDITO,
      validacao$Z
    )
  
  
  metricas$MAE[i] <-
    fmae(
      validacao$PREDITO,
      validacao$Z
    )
  
  
  metricas$R2[i] <-
    desempenho["Rsquared"]
  
  
  metricas$Inc_Robust[i] <-
    finc_robust(
      validacao$PREDITO,
      validacao$Z
    )
  
  
  metricas$mtry[i] <-
    modelo_rf$bestTune$mtry
  
  
  metricas$n_treino[i] <-
    nrow(treino)
  
  
  metricas$n_validacao[i] <-
    nrow(validacao)
  
  
  cat("\nResultados da repetição:\n")
  
  
  print(
    round(
      metricas[
        i,
        c(
          "RMSE",
          "MAE",
          "R2",
          "Inc_Robust"
        )
      ],
      4
    )
  )
  
  
  # ============================================================================
  # 8.7 IMPORTÂNCIA DAS VARIÁVEIS
  # ============================================================================
  
  # Obtém a importância relativa do modelo
  imp <- varImp(
    modelo_rf,
    scale = TRUE
  )$importance
  
  
  # Nome da variável
  imp$Variavel <-
    rownames(imp)
  
  
  # ============================================================================
  # 8.7.1 NORMALIZAÇÃO PARA SOMAR 100%
  # ============================================================================
  
  # Cada repetição terá soma das importâncias = 100%
  
  imp$Importancia_percentual <-
    (
      imp$Overall /
        sum(imp$Overall)
    ) * 100
  
  
  imp$Repeticao <- i
  
  
  imp$Seed <-
    vrandom[i]
  
  
  # Armazena os resultados
  importancias_rep <- bind_rows(
    importancias_rep,
    imp[, c(
      "Variavel",
      "Overall",
      "Importancia_percentual",
      "Repeticao",
      "Seed"
    )]
  )
  
  
  # Conferência
  cat(
    "Soma da importância percentual nesta repetição:",
    round(
      sum(
        imp$Importancia_percentual
      ),
      2
    ),
    "%\n"
  )
  
  
  # ============================================================================
  # 8.8 GRÁFICO OBSERVADO X PREDITO
  # ============================================================================
  
  grafico <- ggplot(
    validacao,
    aes(
      x = Z,
      y = PREDITO
    )
  ) +
    
    geom_point(
      alpha = 0.6
    ) +
    
    geom_abline(
      intercept = 0,
      slope = 1,
      linetype = "dashed"
    ) +
    
    labs(
      
      title = paste(
        "Observado x Predito - Repetição",
        i
      ),
      
      x =
        "Profundidade observada (m)",
      
      y =
        "Profundidade estimada (m)"
      
    ) +
    
    theme_classic()
  
  
  print(
    grafico
  )
  
  
  ggsave(
    
    paste0(
      "RF_Dispersao_Repeticao_",
      i,
      ".png"
    ),
    
    plot = grafico,
    
    width = 7,
    
    height = 5,
    
    dpi = 300
    
  )
  
}


# ==============================================================================
# 9. RESULTADOS DAS 10 REPETIÇÕES
# ==============================================================================

cat("\n====================================================\n")
cat("RESULTADOS DAS 10 REPETIÇÕES\n")
cat("====================================================\n")


print(
  metricas
)


write.table(
  
  metricas,
  
  file =
    "RF_Resultados_10_Repeticoes.txt",
  
  row.names = FALSE,
  
  sep = ";",
  
  dec = ","
  
)


# ==============================================================================
# 10. RESUMO DAS MÉTRICAS
# ==============================================================================

resumo_metricas <- metricas %>%
  
  summarise(
    
    RMSE_media =
      mean(RMSE),
    
    RMSE_DP =
      sd(RMSE),
    
    RMSE_min =
      min(RMSE),
    
    RMSE_max =
      max(RMSE),
    
    
    MAE_media =
      mean(MAE),
    
    MAE_DP =
      sd(MAE),
    
    MAE_min =
      min(MAE),
    
    MAE_max =
      max(MAE),
    
    
    R2_media =
      mean(R2),
    
    R2_DP =
      sd(R2),
    
    R2_min =
      min(R2),
    
    R2_max =
      max(R2),
    
    
    IncRobust_media =
      mean(Inc_Robust),
    
    IncRobust_DP =
      sd(Inc_Robust),
    
    
    mtry_medio =
      mean(mtry)
    
  )


cat("\n====================================================\n")
cat("MÉTRICAS MÉDIAS DAS 10 REPETIÇÕES\n")
cat("====================================================\n")


print(
  
  resumo_metricas %>%
    
    mutate(
      
      across(
        
        where(is.numeric),
        
        ~ round(
          .x,
          4
        )
        
      )
      
    )
  
)


write.table(
  
  resumo_metricas,
  
  file =
    "RF_Resumo_Metricas_10_Repeticoes.txt",
  
  row.names = FALSE,
  
  sep = ";",
  
  dec = ","
  
)


# ==============================================================================
# 11. IMPORTÂNCIA PERCENTUAL MÉDIA DAS VARIÁVEIS
# ==============================================================================

resumo_importancia <- importancias_rep %>%
  
  group_by(
    Variavel
  ) %>%
  
  summarise(
    
    Importancia_media =
      mean(
        Importancia_percentual
      ),
    
    DP =
      sd(
        Importancia_percentual
      ),
    
    Minimo =
      min(
        Importancia_percentual
      ),
    
    Maximo =
      max(
        Importancia_percentual
      ),
    
    .groups = "drop"
    
  ) %>%
  
  arrange(
    desc(
      Importancia_media
    )
  )


cat("\n====================================================\n")
cat("IMPORTÂNCIA PERCENTUAL MÉDIA DAS VARIÁVEIS\n")
cat("====================================================\n")


resumo_importancia_print <-
  resumo_importancia %>%
  
  mutate(
    
    across(
      
      where(is.numeric),
      
      ~ round(
        .x,
        2
      )
      
    )
    
  )


print(
  resumo_importancia_print
)


# ==============================================================================
# 11.1 CONFERE SE A MÉDIA SOMA 100%
# ==============================================================================

cat(
  "\nSoma das importâncias médias:",
  round(
    sum(
      resumo_importancia$Importancia_media
    ),
    2
  ),
  "%\n"
)


# ==============================================================================
# 12. SALVA IMPORTÂNCIA DAS 10 REPETIÇÕES
# ==============================================================================

write.table(
  
  importancias_rep,
  
  file =
    "RF_Importancia_Todas_Repeticoes.txt",
  
  row.names = FALSE,
  
  sep = ";",
  
  dec = ","
  
)


# ==============================================================================
# 13. SALVA RESUMO DA IMPORTÂNCIA
# ==============================================================================

write.table(
  
  resumo_importancia,
  
  file =
    "RF_Importancia_Percentual_Media.txt",
  
  row.names = FALSE,
  
  sep = ";",
  
  dec = ","
  
)


# ==============================================================================
# 14. GRÁFICO DA IMPORTÂNCIA PERCENTUAL MÉDIA
# ==============================================================================

grafico_importancia <- ggplot(
  
  resumo_importancia,
  
  aes(
    
    x = reorder(
      Variavel,
      Importancia_media
    ),
    
    y =
      Importancia_media
    
  )
  
) +
  
  
  geom_col(
    width = 0.65
  ) +
  
  
  # Barra de erro:
  # média ± 1 desvio-padrão
  geom_errorbar(
    
    aes(
      
      ymin = pmax(
        0,
        Importancia_media - DP
      ),
      
      ymax =
        Importancia_media + DP
      
    ),
    
    width = 0.15
    
  ) +
  
  
  # Mostra o percentual em cada barra
  geom_text(
    
    aes(
      
      label = paste0(
        round(
          Importancia_media,
          1
        ),
        "%"
      )
      
    ),
    
    hjust = -0.15,
    
    size = 4
    
  ) +
  
  
  coord_flip() +
  
  
  labs(
    
    title =
      "Importância relativa das variáveis",
    
    x =
      "Variável",
    
    y =
      "Importância relativa média (%)"
    
  ) +
  
  
  theme_classic() +
  
  
  expand_limits(
    
    y =
      max(
        resumo_importancia$Importancia_media +
          resumo_importancia$DP
      ) * 1.15
    
  )


print(
  grafico_importancia
)


ggsave(
  
  "RF_Importancia_Percentual_Media.png",
  
  plot =
    grafico_importancia,
  
  width = 7,
  
  height = 5,
  
  dpi = 300
  
)


# ==============================================================================
# 15. SALVA AS PREDIÇÕES DOS 30% DE VALIDAÇÃO
# ==============================================================================

write.table(
  
  predicoes_validacao,
  
  file =
    "RF_Predicoes_Validacao_10_Repeticoes.txt",
  
  row.names = FALSE,
  
  sep = ";",
  
  dec = ","
  
)


# ==============================================================================
# 16. FINALIZAÇÃO
# ==============================================================================

cat("\n====================================================\n")
cat("PROCESSAMENTO 70/30 CONCLUÍDO COM SUCESSO!\n")
cat("====================================================\n")


cat("\nArquivos principais gerados:\n")

cat(
  "- RF_Resultados_10_Repeticoes.txt\n"
)

cat(
  "- RF_Resumo_Metricas_10_Repeticoes.txt\n"
)

cat(
  "- RF_Importancia_Todas_Repeticoes.txt\n"
)

cat(
  "- RF_Importancia_Percentual_Media.txt\n"
)

cat(
  "- RF_Importancia_Percentual_Media.png\n"
)

cat(
  "- RF_Predicoes_Validacao_10_Repeticoes.txt\n"
)

cat(
  "- 10 gráficos de dispersão\n"
)