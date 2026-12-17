# Credit card default risk app
# Scores a client with all four models (lasso, XGBoost, SVM, neural network) and compares them.
# The neural network is computed in plain R from its saved weights, so no Python is needed.

library(shiny)
library(dplyr)
library(recipes)
library(parsnip)
library(workflows)
library(glmnet)
library(xgboost)
library(kernlab)

lasso_model  <- readRDS("lasso_model.rds")
xgb_model    <- readRDS("xgb_model.rds")
svm_model    <- readRDS("svm_model.rds")
dnn_model    <- readRDS("dnn_model.rds")
settings     <- readRDS("settings.rds")
test_clients <- read.csv("test_clients.csv")

model_names <- c("Lasso logistic", "XGBoost", "SVM (RBF)", "Deep neural network")
thresholds  <- settings$thresholds$threshold[match(model_names, settings$thresholds$model)]
final_name  <- settings$final

months <- c("September", "August", "July", "June", "May", "April")
status_choices <- setNames(as.character(-2:8),
                           c("No credit used (-2)", "Paid in full (-1)", "Revolving credit (0)",
                             paste(1:8, "month(s) late")))
sex_levels <- c("Male", "Female")
edu_levels <- c("Graduate school", "University", "High school", "Other")
mar_levels <- c("Married", "Single", "Other")
num_vars   <- c("LIMIT_BAL", "AGE", paste0("PAY_", 1:6), paste0("BILL_AMT", 1:6), paste0("PAY_AMT", 1:6))

ui <- fluidPage(
  titlePanel("Credit card default risk: comparing four models"),
  p("Enter a client's details, or load a client from the held-out test set, then click Predict.",
    "Each model returns the probability that the client defaults on next month's payment."),
  tabsetPanel(
    tabPanel("Single client",
             br(),
             fluidRow(
               column(3,
                      h4("Profile"),
                      numericInput("LIMIT_BAL", "Credit limit (NT$)", 50000, min = 10000, step = 10000),
                      selectInput("SEX", "Sex", sex_levels),
                      selectInput("EDUCATION", "Education", edu_levels, selected = "University"),
                      selectInput("MARRIAGE", "Marital status", mar_levels, selected = "Single"),
                      numericInput("AGE", "Age (years)", 35, min = 21, max = 79)),
               column(3,
                      h4("Repayment status"),
                      lapply(1:6, function(i) selectInput(paste0("PAY_", i), months[i], status_choices, selected = "0"))),
               column(3,
                      h4("Bill amount (NT$)"),
                      lapply(1:6, function(i) numericInput(paste0("BILL_AMT", i), months[i], 20000))),
               column(3,
                      h4("Amount paid (NT$)"),
                      lapply(1:6, function(i) numericInput(paste0("PAY_AMT", i), months[i], 2000, min = 0)))),
             actionButton("random", "Load a random test client"),
             actionButton("predict", "Predict", class = "btn-primary"),
             hr(),
             uiOutput("summary"),
             tableOutput("comparison"),
             uiOutput("actual_outcome")),
    tabPanel("Batch prediction",
             br(),
             p("Upload a CSV with the 23 predictor columns, in the same format as test_clients.csv.",
               "SEX, EDUCATION and MARRIAGE must use the labels shown in the single-client form."),
             fileInput("file", "Choose CSV file", accept = ".csv"),
             downloadButton("download", "Download predictions"),
             br(), br(),
             tableOutput("batch"))))

server <- function(input, output, session) {
  
  actual <- reactiveVal(NULL)
  
  # Fill the form with a random client from the held-out test set
  observeEvent(input$random, {
    client <- test_clients[sample(nrow(test_clients), 1), ]
    for (v in c("LIMIT_BAL", "AGE", paste0("BILL_AMT", 1:6), paste0("PAY_AMT", 1:6))) {
      updateNumericInput(session, v, value = client[[v]])
    }
    for (v in c("SEX", "EDUCATION", "MARRIAGE", paste0("PAY_", 1:6))) {
      updateSelectInput(session, v, selected = as.character(client[[v]]))
    }
    actual(client$default)
  })
  
  probs <- eventReactive(input$predict, {
    new_client <- tibble(SEX = factor(input$SEX, levels = sex_levels),
                         EDUCATION = factor(input$EDUCATION, levels = edu_levels),
                         MARRIAGE = factor(input$MARRIAGE, levels = mar_levels))
    for (v in num_vars) new_client[[v]] <- as.numeric(input[[v]])
    # Neural network forward pass in plain R: dense + batch norm + ReLU hidden layers, sigmoid output
    h <- bake(dnn_model$recipe, new_data = new_client, all_predictors(), composition = "matrix")
    w <- dnn_model$weights
    n_hidden <- (length(w) - 2) / 6   # dense kernel, bias, BN gamma, beta, moving mean, moving variance
    for (k in 1:n_hidden) {
      s <- 6 * (k - 1)
      z <- sweep(h %*% w[[s + 1]], 2, w[[s + 2]], "+")
      z <- sweep(sweep(z, 2, w[[s + 5]], "-"), 2, sqrt(w[[s + 6]] + 1e-3), "/")
      z <- sweep(sweep(z, 2, w[[s + 3]], "*"), 2, w[[s + 4]], "+")
      h <- pmax(z, 0)
    }
    h <- 1 / (1 + exp(-(h %*% w[[length(w) - 1]] + as.numeric(w[[length(w)]]))))
    c(predict(lasso_model, new_client, type = "prob")$.pred_Yes,
      predict(xgb_model, new_client, type = "prob")$.pred_Yes,
      predict(svm_model, new_client, type = "prob")$.pred_Yes,
      as.vector(h))
  })
  
  output$summary <- renderUI({
    p_all <- probs()
    flagged <- p_all >= thresholds
    final_prob <- p_all[model_names == final_name]
    final_flag <- flagged[model_names == final_name]
    tagList(
      h3(sprintf("Final model (%s): %.1f%% probability of default", final_name, 100 * final_prob)),
      h4(if (final_flag) "Flag for review" else "No action needed"),
      p(sprintf("%s average risk (the average default rate is 22%%).",
                if (final_prob >= 0.22) "Above" else "Below")),
      p(sprintf("%d of 4 models flag this client for review. %s", sum(flagged),
                if (sum(flagged) %in% c(0, 4)) "The models agree." else "The models disagree, so this is a borderline client.")))
  })
  
  output$comparison <- renderTable({
    p_all <- probs()
    tibble(Model = ifelse(model_names == final_name, paste(model_names, "(final)"), model_names),
           `Probability of default` = sprintf("%.1f%%", 100 * p_all),
           Threshold = sprintf("%.2f", thresholds),
           Decision = ifelse(p_all >= thresholds, "Flag for review", "No action needed"))
  })
  
  output$actual_outcome <- renderUI({
    req(probs())
    if (!is.null(actual())) p(strong("Actual outcome for the loaded test client (did they default?): "), actual())
  })
  
  batch_preds <- reactive({
    req(input$file)
    new_data <- read.csv(input$file$datapath) %>%
      mutate(SEX = factor(SEX, levels = sex_levels),
             EDUCATION = factor(EDUCATION, levels = edu_levels),
             MARRIAGE = factor(MARRIAGE, levels = mar_levels))
    h <- bake(dnn_model$recipe, new_data = new_data, all_predictors(), composition = "matrix")
    w <- dnn_model$weights
    n_hidden <- (length(w) - 2) / 6   # dense kernel, bias, BN gamma, beta, moving mean, moving variance
    for (k in 1:n_hidden) {
      s <- 6 * (k - 1)
      z <- sweep(h %*% w[[s + 1]], 2, w[[s + 2]], "+")
      z <- sweep(sweep(z, 2, w[[s + 5]], "-"), 2, sqrt(w[[s + 6]] + 1e-3), "/")
      z <- sweep(sweep(z, 2, w[[s + 3]], "*"), 2, w[[s + 4]], "+")
      h <- pmax(z, 0)
    }
    h <- 1 / (1 + exp(-(h %*% w[[length(w) - 1]] + as.numeric(w[[length(w)]]))))
    p_all <- cbind(predict(lasso_model, new_data, type = "prob")$.pred_Yes,
                   predict(xgb_model, new_data, type = "prob")$.pred_Yes,
                   predict(svm_model, new_data, type = "prob")$.pred_Yes,
                   as.vector(h))
    new_data %>%
      mutate(prob_lasso = p_all[, 1], prob_xgboost = p_all[, 2],
             prob_svm = p_all[, 3], prob_neural_net = p_all[, 4],
             models_flagging = rowSums(sweep(p_all, 2, thresholds, ">=")))
  })
  
  output$batch <- renderTable({
    batch_preds() %>%
      select(LIMIT_BAL, PAY_1, starts_with("prob_"), models_flagging, any_of("default")) %>%
      head(20)
  }, digits = 3)
  
  output$download <- downloadHandler(
    filename = "predictions.csv",
    content = function(file) write.csv(batch_preds(), file, row.names = FALSE))
}

shinyApp(ui, server)

