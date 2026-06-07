# 🏥 Disease Prediction System Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

An end-to-end **Machine Learning system** for predicting multiple diseases — currently supporting **Diabetes** and **Heart Disease**. The project features automated EDA, multiple ML models with hyperparameter tuning, SHAP-based explainability, and an interactive Streamlit dashboard.

---

## 📑 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Datasets](#datasets)
- [Installation](#installation)
- [Usage](#usage)
  - [Training Models](#training-models)
  - [Running the Dashboard](#running-the-dashboard)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Screenshots](#screenshots)
- [Results](#results)
- [Explainability](#explainability)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

## 🔍 Overview

The **Disease Prediction System** leverages classical and ensemble machine learning algorithms to predict the likelihood of a patient having a particular disease based on diagnostic measurements. The system is designed with a **modular, production-ready architecture** that makes it easy to add new diseases, swap models, or integrate into larger healthcare pipelines.

### Currently Supported Diseases

| Disease | Dataset | Samples | Features |
|---------|---------|---------|----------|
| Diabetes | Pima Indians Diabetes | 768 | 8 |
| Heart Disease | UCI Heart Disease | 303 | 13 |

### Models Implemented

- **Logistic Regression** — Interpretable baseline
- **Random Forest** — Robust ensemble method
- **Gradient Boosting (XGBoost-style)** — High-performance boosting
- **Support Vector Machine (SVM)** — Effective in high-dimensional spaces
- **K-Nearest Neighbors (KNN)** — Instance-based learning

---

## ✨ Features

- 🩺 **Multi-Disease Prediction** — Diabetes and Heart Disease with a plug-and-play architecture for adding more
- 🤖 **Multiple ML Models** — 5 algorithms with GridSearch / RandomizedSearch hyperparameter tuning
- 📊 **Interactive Streamlit Dashboard** — Real-time predictions with user-friendly input forms
- 🔬 **SHAP Explainability** — Understand *why* a model made a specific prediction
- 📈 **Automated EDA & Reporting** — Distribution plots, correlation heatmaps, feature importance charts
- 🏗️ **Production-Ready Code** — Modular design, type hints, docstrings, logging, error handling
- ⚖️ **Imbalanced Data Handling** — SMOTE oversampling via `imbalanced-learn`
- 📄 **Comprehensive Reports** — Auto-generated classification reports, ROC curves, confusion matrices

---

## 📁 Project Structure

```
Disease Prediction System Using Machine Learning/
│
├── main.py                     # Main entry point — orchestrates full pipeline
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation (this file)
│
├── src/                        # Source code modules
│   ├── __init__.py
│   ├── utils.py                # Utility functions (logging, dirs, downloads)
│   ├── preprocessing.py        # Data cleaning, scaling, splitting
│   ├── train.py                # Model training & hyperparameter tuning
│   └── evaluate.py             # Evaluation metrics, plots, reports
│
├── app/                        # Streamlit web application
│   └── streamlit_app.py        # Interactive disease prediction dashboard
│
├── datasets/                   # Raw and processed datasets
│   └── .gitkeep
│
├── models/                     # Saved trained models (.joblib)
│   └── .gitkeep
│
├── reports/                    # Generated reports, metrics, plots
│   └── .gitkeep
│
├── images/                     # Screenshots and visualisations
│   └── .gitkeep
│
└── notebooks/                  # Jupyter notebooks for exploration
    └── .gitkeep
```

---

## 📊 Datasets

### 1. Pima Indians Diabetes Dataset

- **Source:** [Kaggle — Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Samples:** 768
- **Features:** 8 medical predictors + 1 binary target (`Outcome`)
- **Features include:** Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age

### 2. UCI Heart Disease Dataset

- **Source:** [UCI ML Repository — Heart Disease](https://archive.ics.uci.edu/ml/datasets/heart+disease) / [Kaggle Mirror](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)
- **Samples:** 303
- **Features:** 13 clinical attributes + 1 binary target (`target`)
- **Features include:** age, sex, cp (chest pain type), trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal

> **Note:** Datasets are automatically downloaded when you run the pipeline. You can also place them manually in the `datasets/` directory.

---

## ⚙️ Installation

### Prerequisites

- Python 3.11 or higher
- pip package manager
- Git (optional, for cloning)

### Steps

```bash
# Clone the repository
git clone https://github.com/your-username/disease-prediction-system.git
cd "Disease Prediction System Using Machine Learning"

# Create a virtual environment (recommended)
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Training Models

```bash
# Train models for ALL supported diseases
python main.py

# Train only Diabetes prediction models
python main.py --disease diabetes

# Train only Heart Disease prediction models
python main.py --disease heart

# Skip dataset download (if data already exists locally)
python main.py --skip-download

# Combine flags
python main.py --disease diabetes --skip-download
```

### Running the Dashboard

```bash
# Launch the interactive Streamlit dashboard
streamlit run app/streamlit_app.py

# Alternatively, if the 'streamlit' command is not on your PATH:
python -m streamlit run app/streamlit_app.py
```

The dashboard will open in your default browser at `http://localhost:8501`.

---

## 🧠 Machine Learning Pipeline

### 1. Data Preprocessing

| Step | Description |
|------|-------------|
| **Missing Value Handling** | Imputation of zero-valued features (Glucose, BP, etc.) with median values |
| **Outlier Detection** | IQR-based outlier capping for numerical features |
| **Feature Scaling** | StandardScaler normalization for distance-based models |
| **Train/Test Split** | 80/20 stratified split to preserve class distribution |
| **Class Balancing** | SMOTE oversampling for imbalanced datasets |

### 2. Models & Hyperparameter Tuning

| Model | Tuning Method | Key Hyperparameters |
|-------|---------------|---------------------|
| Logistic Regression | GridSearchCV | C, penalty, solver |
| Random Forest | RandomizedSearchCV | n_estimators, max_depth, min_samples_split |
| Gradient Boosting | RandomizedSearchCV | n_estimators, learning_rate, max_depth |
| SVM | GridSearchCV | C, kernel, gamma |
| KNN | GridSearchCV | n_neighbors, weights, metric |

### 3. Evaluation Metrics

- **Accuracy** — Overall correct predictions
- **Precision** — Positive predictive value
- **Recall (Sensitivity)** — True positive rate
- **F1-Score** — Harmonic mean of precision and recall
- **ROC-AUC** — Area under the receiver operating characteristic curve
- **Confusion Matrix** — Visual breakdown of TP, TN, FP, FN

---

## 📸 Screenshots

> Screenshots will be added after running the application and generating visualisations.

**Expected screenshots include:**
- 📊 EDA — Feature distribution plots and correlation heatmaps
- 📈 Model comparison — Bar charts comparing model accuracies
- 🔄 Confusion matrices — Side-by-side comparison across models
- 📉 ROC curves — Overlaid ROC curves for all models
- 🌐 Streamlit Dashboard — Input form and prediction results
- 🔬 SHAP plots — Feature importance and force plots

---

## 📈 Results

### Expected Performance Ranges

| Disease | Best Model (Expected) | Accuracy Range | ROC-AUC Range |
|---------|----------------------|----------------|---------------|
| Diabetes | Gradient Boosting / Random Forest | 75 – 82 % | 0.80 – 0.87 |
| Heart Disease | Gradient Boosting / SVM | 82 – 90 % | 0.85 – 0.93 |

> **Note:** Actual results may vary depending on random seeds and data splits. Detailed results are saved in the `reports/` directory after training.

### Model Comparison Approach

1. All models are trained on the same preprocessed data
2. Evaluation uses the held-out test set (20 % stratified split)
3. The **best model** is selected based on the highest **ROC-AUC** score
4. Full classification reports are generated for every model

---

## 🔬 Explainability

### SHAP (SHapley Additive exPlanations)

The system integrates **SHAP** to provide transparent, interpretable predictions:

- **Global Feature Importance** — Which features matter most across the entire dataset
- **Summary Plots** — Beeswarm plots showing feature impact distributions
- **Force Plots** — Per-prediction explanations showing how each feature pushes the prediction
- **Dependence Plots** — How a single feature's value affects the model's output

SHAP values are computed for the best-performing model and saved alongside reports, making it easy to audit and trust model decisions — a critical requirement for healthcare ML applications.

---

## 🔮 Future Improvements

- 🧬 **Deep Learning Models** — Neural Networks (MLP, TabNet) for potentially higher accuracy
- 🏥 **More Diseases** — Liver Disease, Kidney Disease, Cancer prediction modules
- 🌐 **REST API** — FastAPI backend for programmatic access and microservice integration
- 🐳 **Docker Containerization** — Reproducible deployment with Docker & Docker Compose
- 📡 **Real-Time Monitoring** — MLflow / Prometheus dashboards for model drift detection
- 📱 **Mobile Application** — React Native or Flutter frontend for on-the-go predictions
- 🏢 **EHR Integration** — Connectors for HL7 FHIR / electronic health record systems
- 🧪 **A/B Testing Framework** — Compare model versions in production
- 📊 **Advanced Feature Engineering** — Automated feature selection with Boruta / RFECV

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

### Guidelines

- Follow PEP 8 style guidelines
- Add type hints and docstrings to all functions
- Include unit tests for new features
- Update documentation as needed

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2026 Disease Prediction System

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 🙏 Acknowledgments

### Datasets
- [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) — Originally from the National Institute of Diabetes and Digestive and Kidney Diseases
- [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+disease) — Principal investigators: Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano

### Libraries & Frameworks
- [scikit-learn](https://scikit-learn.org/) — Machine learning in Python
- [Streamlit](https://streamlit.io/) — Rapid ML web app development
- [SHAP](https://github.com/slundberg/shap) — Model interpretability
- [imbalanced-learn](https://imbalanced-learn.org/) — Handling imbalanced datasets
- [pandas](https://pandas.pydata.org/) & [NumPy](https://numpy.org/) — Data manipulation
- [Matplotlib](https://matplotlib.org/) & [Seaborn](https://seaborn.pydata.org/) — Visualisation
- [Plotly](https://plotly.com/python/) — Interactive charts

---

<p align="center">
  Made with ❤️ for better healthcare through AI
</p>
