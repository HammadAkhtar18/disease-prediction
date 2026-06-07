# Heart — Detailed Evaluation Report

## Overview

This report evaluates **3 models** trained for **heart** prediction and selects the best performer.

---

## logistic_regression

| Metric | Value |
|--------|-------|
| Accuracy | 0.8852 |
| Precision | 0.8387 |
| Recall | 0.9286 |
| F1 | 0.8814 |
| Roc Auc | 0.9621 |

![Confusion Matrix](../images/heart_logistic_regression_confusion_matrix.png)

![Feature Importance](../images/heart_logistic_regression_feature_importance.png)

---

## random_forest

| Metric | Value |
|--------|-------|
| Accuracy | 0.8852 |
| Precision | 0.8387 |
| Recall | 0.9286 |
| F1 | 0.8814 |
| Roc Auc | 0.9508 |

![Confusion Matrix](../images/heart_random_forest_confusion_matrix.png)

![Feature Importance](../images/heart_random_forest_feature_importance.png)

---

## svm

| Metric | Value |
|--------|-------|
| Accuracy | 0.8852 |
| Precision | 0.8387 |
| Recall | 0.9286 |
| F1 | 0.8814 |
| Roc Auc | 0.9524 |

![Confusion Matrix](../images/heart_svm_confusion_matrix.png)

---

## ROC Curves

![ROC Curves](../images/heart_roc_curves.png)

## Observations

- The **logistic_regression** model achieved the highest F1 score of **0.8814** and has been selected as the production model.

- Confusion matrices above show per-model error distributions.

- ROC curves compare discrimination ability across all models.
