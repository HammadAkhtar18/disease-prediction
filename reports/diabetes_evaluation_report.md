# Diabetes — Detailed Evaluation Report

## Overview

This report evaluates **3 models** trained for **diabetes** prediction and selects the best performer.

---

## logistic_regression

| Metric | Value |
|--------|-------|
| Accuracy | 0.6948 |
| Precision | 0.5507 |
| Recall | 0.7037 |
| F1 | 0.6179 |
| Roc Auc | 0.7924 |

![Confusion Matrix](../images/diabetes_logistic_regression_confusion_matrix.png)

![Feature Importance](../images/diabetes_logistic_regression_feature_importance.png)

---

## random_forest

| Metric | Value |
|--------|-------|
| Accuracy | 0.7468 |
| Precision | 0.6190 |
| Recall | 0.7222 |
| F1 | 0.6667 |
| Roc Auc | 0.8254 |

![Confusion Matrix](../images/diabetes_random_forest_confusion_matrix.png)

![Feature Importance](../images/diabetes_random_forest_feature_importance.png)

---

## svm

| Metric | Value |
|--------|-------|
| Accuracy | 0.7208 |
| Precision | 0.5965 |
| Recall | 0.6296 |
| F1 | 0.6126 |
| Roc Auc | 0.8009 |

![Confusion Matrix](../images/diabetes_svm_confusion_matrix.png)

---

## ROC Curves

![ROC Curves](../images/diabetes_roc_curves.png)

## Observations

- The **random_forest** model achieved the highest F1 score of **0.6667** and has been selected as the production model.

- Confusion matrices above show per-model error distributions.

- ROC curves compare discrimination ability across all models.
