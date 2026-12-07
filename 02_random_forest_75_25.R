# ==============================================================================
# RANDOM FOREST - GERAÇÃO DOS MDPs COM PREDIÇÕES FORA DO TREINAMENTO
# VALIDAÇÃO CRUZADA EM 4 DOBRAS
# ==============================================================================


# ==============================================================================
# 0. LIMPEZA DO AMBIENTE
# ==============================================================================

rm(list = ls())


# ==============================================================================
# 1. PACOTES
# ==============================================================================

library(caret)
library(dplyr)
library(randomForest)


# ==============================================================================
# 2. IDENTIFICAÇÃO DO PAR DE MODELOS
# ==============================================================================

# ALTERAR para:
# "M1_M2" -> abordagem por pontos
# "M3_M4" -> abordagem por pixels

par_modelos <- "M1_M2"


if (par_modelos == "M1_M2") {
  
  nome_completo <- "M1"
  nome_buffer   <- "M2"
  
} else if (par_modelos == "M3_M4") {
  
  nome_completo <- "M3"
  nome_buffer   <- "M4"
  
} else {
  
  stop("Use 'M1_M2' ou 'M3_M4' em par_modelos.")
}


# ==============================================================================
# 3. SEMENTE PARA REPRODUTIBILIDADE
# ==============================================================================

set.seed(310)


# ==============================================================================
# 4. FUNÇÃO PARA LER E PREPARAR OS DADOS
# ==============================================================================

preparar_dados <- function(arquivo) {
  
  dados <- read.csv(
    arquivo,
    header = TRUE,
    sep = ","
  )
  
  colnames(dados) <- toupper(trimws(colnames(dados)))
  
  
  # Cria ID caso não exista
  if (!"ID" %in% colnames(dados)) {
    dados$ID <- seq_len(nrow(dados))
  }
  
  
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
    select(all_of(colunas_interesse)) %>%
    na.omit() %>%
    filter(
      is.finite(Z),
      is.finite(AZUL),
      is.finite(VERDE),
      is.finite(VERMELHO),
      is.finite(NIR),
      is.finite(NDTI),
      is.finite(NDWI)
    )
  
  
  # Chave espacial para identificar observações comuns.
  # Usa X e Y com precisão milimétrica.
  
  dados$CHAVE <- paste0(
    sprintf("%.3f", dados$X),
    "_",
    sprintf("%.3f", dados$Y)
  )
  
  
  if (anyDuplicated(dados$CHAVE) > 0) {
    stop(
      "Existem coordenadas X/Y repetidas na base. ",
      "Precisamos conferir antes de continuar."
    )
  }
  
  
  dados
}


# ==============================================================================
# 5. LEITURA DAS DUAS BASES
# ==============================================================================

cat(
  "\nSelecione primeiro o arquivo do modelo ",
  nome_completo,
  " (SEM exclusão da borda)...\n",
  sep = ""
)

arquivo_completo <- file.choose()


cat(
  "\nAgora selecione o arquivo do modelo ",
  nome_buffer,
  " (COM buffer interno de 10 m)...\n",
  sep = ""
)

arquivo_buffer <- file.choose()


dados_completo <- preparar_dados(arquivo_completo)

dados_buffer <- preparar_dados(arquivo_buffer)


cat("\n========================================\n")
cat("OBSERVAÇÕES NAS BASES\n")
cat("========================================\n")

cat(
  nome_completo, ":",
  nrow(dados_completo),
  "\n"
)

cat(
  nome_buffer, ":",
  nrow(dados_buffer),
  "\n"
)


# ==============================================================================
# 6. CONFERE SE A BASE COM BUFFER É SUBCONJUNTO DA BASE COMPLETA
# ==============================================================================

nao_encontrados <- setdiff(
  dados_buffer$CHAVE,
  dados_completo$CHAVE
)


if (length(nao_encontrados) > 0) {
  
  stop(
    "\nExistem ",
    length(nao_encontrados),
    " observações da base com buffer que não foram encontradas ",
    "na base completa pelas coordenadas X/Y."
  )
  
}


cat(
  "\nTodas as observações de ",
  nome_buffer,
  " foram encontradas em ",
  nome_completo,
  ".\n",
  sep = ""
)


# ==============================================================================
# 7. CRIA AS 4 DOBRAS
# ==============================================================================

# Primeiro criamos as dobras na base COM BUFFER.
# Assim, todas as observações da área comum recebem uma dobra fixa.

set.seed(310)

fold_buffer <- sample(
  rep(
    1:4,
    length.out = nrow(dados_buffer)
  )
)

dados_buffer$FOLD <- fold_buffer


# Transfere essas mesmas dobras para as observações comuns da base completa

mapa_folds <- dados_buffer %>%
  select(
    CHAVE,
    FOLD
  )


dados_completo <- dados_completo %>%
  left_join(
    mapa_folds,
    by = "CHAVE"
  )


# Observações que existem somente na faixa marginal

indice_margem <- which(
  is.na(dados_completo$FOLD)
)


# Distribui aleatoriamente as observações marginais entre as quatro dobras

if (length(indice_margem) > 0) {
  
  set.seed(311)
  
  dados_completo$FOLD[indice_margem] <- sample(
    rep(
      1:4,
      length.out = length(indice_margem)
    )
  )
  
}


dados_completo$FOLD <- as.integer(dados_completo$FOLD)
dados_buffer$FOLD   <- as.integer(dados_buffer$FOLD)


cat("\nDistribuição das dobras -", nome_completo, "\n")
print(table(dados_completo$FOLD))

cat("\nDistribuição das dobras -", nome_buffer, "\n")
print(table(dados_buffer$FOLD))


# ==============================================================================
# 8. CONTROLE DA VALIDAÇÃO CRUZADA INTERNA
# ==============================================================================

# Esta etapa ocorre SOMENTE dentro dos 75% usados para treinamento
# em cada rodada.
#
# O caret testa automaticamente configurações internas do RF
# e seleciona aquela com menor MAE.

ctrl_interno <- trainControl(
  method = "cv",
  number = 5
)


# ==============================================================================
# 9. FUNÇÃO PARA GERAR PREDIÇÕES FORA DO TREINAMENTO
# ==============================================================================

predicao_4fold <- function(dados, nome_modelo) {
  
  cat("\n========================================\n")
  cat("PROCESSANDO:", nome_modelo, "\n")
  cat("========================================\n")
  
  
  # Vetor onde serão guardadas as previsões
  dados$Z_RF <- NA_real_
  
  
  # Lista para armazenar os quatro modelos
  modelos <- vector(
    mode = "list",
    length = 4
  )
  
  
  for (k in 1:4) {
    
    cat(
      "\n--- Dobra ",
      k,
      " de 4 ---\n",
      sep = ""
    )
    
    
    treino <- dados %>%
      filter(FOLD != k)
    
    
    predicao <- dados %>%
      filter(FOLD == k)
    
    
    cat(
      "Treinamento:",
      nrow(treino),
      "observações\n"
    )
    
    cat(
      "Predição:",
      nrow(predicao),
      "observações\n"
    )
    
    
    # Semente específica para cada dobra
    
    set.seed(310 + k)
    
    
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
      
      metric = "MAE",
      
      tuneLength = 2,
      
      trControl = ctrl_interno
      
    )
    
    
    # Prediz SOMENTE as observações que ficaram fora do treinamento
    
    pred_k <- predict(
      modelo_rf,
      newdata = predicao
    )
    
    
    # Grava as previsões nas posições correspondentes
    
    dados$Z_RF[dados$FOLD == k] <- pred_k
    
    
    # Guarda o modelo daquela dobra
    
    modelos[[k]] <- modelo_rf
    
    
    cat(
      "Configuração selecionada na dobra:",
      modelo_rf$bestTune$mtry,
      "\n"
    )
    
  }
  
  
  # Confere se 100% das observações receberam previsão
  
  if (any(is.na(dados$Z_RF))) {
    
    stop(
      "Existem observações sem previsão em ",
      nome_modelo,
      "."
    )
    
  }
  
  
  # Diferença apenas para espacialização/conferência.
  # NÃO é utilizada como métrica da avaliação 70/30.
  
  dados$DIF_RF <- dados$Z - dados$Z_RF
  
  
  cat(
    "\n100% das observações de ",
    nome_modelo,
    " receberam previsão fora do treinamento.\n",
    sep = ""
  )
  
  
  return(
    list(
      dados = dados,
      modelos = modelos
    )
  )
}


# ==============================================================================
# 10. EXECUTA OS DOIS MODELOS DO PAR
# ==============================================================================

resultado_completo <- predicao_4fold(
  dados_completo,
  nome_completo
)


resultado_buffer <- predicao_4fold(
  dados_buffer,
  nome_buffer
)


# ==============================================================================
# 11. FUNÇÃO PARA SALVAR RESULTADOS
# ==============================================================================

salvar_resultado <- function(resultado, nome_modelo) {
  
  dados_final <- resultado$dados
  
  
  resultado_qgis <- dados_final %>%
    select(
      ID,
      X,
      Y,
      Z,
      Z_RF,
      DIF_RF,
      FOLD,
      AZUL,
      VERDE,
      VERMELHO,
      NIR,
      NDTI,
      NDWI
    )
  
  
  nome_csv <- paste0(
    nome_modelo,
    "_RF_PREDICAO_4FOLD.csv"
  )
  
  
  write.csv(
    resultado_qgis,
    file = nome_csv,
    row.names = FALSE
  )
  
  
  # Salva os quatro modelos utilizados
  
  nome_rds <- paste0(
    nome_modelo,
    "_RF_MODELOS_4FOLD.rds"
  )
  
  
  saveRDS(
    resultado$modelos,
    file = nome_rds
  )
  
  
  cat(
    "\nArquivo para o QGIS:",
    nome_csv,
    "\n"
  )
  
  cat(
    "Modelos salvos:",
    nome_rds,
    "\n"
  )
  
  
  cat(
    "\nResumo das profundidades observadas - ",
    nome_modelo,
    ":\n",
    sep = ""
  )
  
  print(
    summary(
      dados_final$Z
    )
  )
  
  
  cat(
    "\nResumo das profundidades estimadas - ",
    nome_modelo,
    ":\n",
    sep = ""
  )
  
  print(
    summary(
      dados_final$Z_RF
    )
  )
  
}


# ==============================================================================
# 12. SALVA OS DOIS RESULTADOS
# ==============================================================================

salvar_resultado(
  resultado_completo,
  nome_completo
)


salvar_resultado(
  resultado_buffer,
  nome_buffer
)


# ==============================================================================
# 13. FINALIZAÇÃO
# ==============================================================================

cat("\n====================================================\n")
cat("PROCESSAMENTO 4-FOLD CONCLUÍDO!\n")
cat("====================================================\n")

cat(
  "\nAs observações comuns entre ",
  nome_completo,
  " e ",
  nome_buffer,
  " foram mantidas nas mesmas dobras.\n",
  sep = ""
)

cat(
  "\nCada observação foi prevista uma única vez,",
  " sempre quando estava fora do conjunto de treinamento.\n"
)