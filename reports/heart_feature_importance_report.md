# Heart — Feature Importance Report

## Features Used

| # | Feature |
|---|---------|
| 1 | age |
| 2 | sex |
| 3 | cp |
| 4 | trestbps |
| 5 | chol |
| 6 | fbs |
| 7 | restecg |
| 8 | thalach |
| 9 | exang |
| 10 | oldpeak |
| 11 | slope |
| 12 | ca |
| 13 | thal |

## logistic_regression

![logistic_regression Feature Importance](../images/heart_logistic_regression_feature_importance.png)

## random_forest

![random_forest Feature Importance](../images/heart_random_forest_feature_importance.png)

## Observations

- Feature importance rankings vary across model families.  Tree-based models expose native importances while linear models use absolute coefficient magnitudes as a proxy.

- Non-linear SVM kernels do not provide direct feature-level importances and are therefore omitted.
