# Diabetes — Model Comparison Report

## Performance Summary

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| logistic_regression | 0.6948 | 0.5507 | 0.7037 | 0.6179 | 0.7924 |
| random_forest | 0.7468 | 0.6190 | 0.7222 | 0.6667 | 0.8254 |
| svm | 0.7208 | 0.5965 | 0.6296 | 0.6126 | 0.8009 |

**Best model (by F1):** `random_forest`

![Model Comparison](../images/diabetes_model_comparison.png)
