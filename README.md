# statistical_learning_exam (Predicting Credit Card Default)
This is our code repository for the statistical learning exam

This repository contains the code for our Statistical Learning II exam.
We built models that predict whether a credit card client will fail to pay
(default) next month, and an app that makes these predictions.

**Group members**
- Nabayima Fatuma
- Kuzira Cynthia

## What the project does

We used data on 30,000 credit card clients of a bank in Taiwan. For each
client we know the credit limit, age, sex, education, marital status, and six
months of bills, payments and repayment status.

We cleaned and explored the data, then trained and compared four models:

1. Lasso logistic regression
2. XGBoost (gradient boosted trees)
3. Support vector machine (SVM) with a radial kernel
4. Deep neural network

XGBoost gave the best results, so we chose it as our final model. The most
important predictors were recent late payments, credit use and the credit
limit.

## Files in this repository

| File or folder | What it is |
|:---------------|:-----------|
| `Exam-report-final.Rmd` | The final report, with all the analysis and explanations |
| `Exam-code.Rmd` | The R code for the analysis |
| `app/` | The Shiny app and the saved models it uses |
| `app_image.png`, `app_image2.png` | Screenshots of the app |

## The app

The app lets you enter a client's details and see the chance that the client
will default, from all four models side by side. You can also upload a CSV
file of many clients and download their predictions.

** Online app:** https://q5rtpm-kuzira-cynthia.shinyapps.io/credit-default-risk/

## Data

The data come from the UCI Machine Learning Repository:

Yeh, I-C. (2009). *Default of Credit Card Clients* [Dataset].
https://doi.org/10.24432/C55S3H

To run the code, download the file `default of credit card clients.xls` and
put it in a folder called `Data` inside the project folder.



