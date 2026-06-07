# Diabetes — Feature Importance Report

## Features Used

| # | Feature |
|---|---------|
| 1 | Pregnancies |
| 2 | Glucose |
| 3 | BloodPressure |
| 4 | SkinThickness |
| 5 | Insulin |
| 6 | BMI |
| 7 | DiabetesPedigreeFunction |
| 8 | Age |

## logistic_regression

![logistic_regression Feature Importance](../images/diabetes_logistic_regression_feature_importance.png)

## random_forest

![random_forest Feature Importance](../images/diabetes_random_forest_feature_importance.png)

## Observations

- Feature importance rankings vary across model families.  Tree-based models expose native importances while linear models use absolute coefficient magnitudes as a proxy.

- Non-linear SVM kernels do not provide direct feature-level importances and are therefore omitted.
