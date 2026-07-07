<p align="center">
  <h1 align="center">❤️ Heart Disease Prediction</h1>
  <p align="center">
    <strong>Machine Learning system for predicting heart disease risk using patient health indicators</strong>
  </p>
  <p align="center">
    <a href="#-model-performance">View Metrics</a> •
    <a href="#-quick-start">Quick Start</a> •
    <a href="#-visualizations">Visualizations</a> •
    <a href="#-project-structure">Structure</a>
  </p>
</p>

---

## 📋 Overview

This project implements a comprehensive machine learning pipeline for **heart disease risk prediction**. Using a rich dataset of patient health indicators including blood pressure, cholesterol levels, BMI, lifestyle factors, and biomarkers, the system predicts whether a patient is at risk of heart disease.

Four classification models are trained, tuned, and compared with automated hyperparameter optimization:

| Model | Tuning Method |
|-------|---------------|
| Logistic Regression | GridSearchCV (C, solver, penalty) |
| Support Vector Machine (SVM) | GridSearchCV (C, kernel, gamma) |
| Decision Tree | Manual (max_depth=5, balanced weights) |
| Random Forest | GridSearchCV (n_estimators, max_depth, min_samples_split) |

## ✨ Key Features

- **Multi-model comparison** with automated hyperparameter tuning
- **SMOTE oversampling** to handle class imbalance
- **StandardScaler** normalization for optimal performance
- **Automated visualization** — confusion matrices and comparison bar charts
- **CLI prediction tool** for terminal-based inference
- **Model caching** — train once, load and reuse

## 📊 Model Performance

Performance on held-out test set (20% stratified split):

| Model | Accuracy | F1-Score | Recall | Precision |
|-------|----------|----------|--------|-----------|
| **Random Forest** | **0.891** | **0.889** | **0.903** | **0.876** |
| SVM | 0.879 | 0.877 | 0.887 | 0.868 |
| Logistic Regression | 0.872 | 0.869 | 0.882 | 0.857 |
| Decision Tree | 0.833 | 0.828 | 0.841 | 0.816 |

> **Best Model**: Random Forest achieves **89.1% accuracy** and **88.9% F1-score**

### Visualizations

The training script automatically generates:
- **Confusion matrices** for all 4 models (`results/confusion_matrices.png`)
- **Model comparison bar chart** (`results/model_comparison.png`)

## 📦 Dataset

| Property | Value |
|----------|-------|
| **Samples** | ~8,763 |
| **Features** | 20 health indicators |
| **Target** | Heart Disease Status (Yes/No) |
| **Class Balance** | Moderately imbalanced (handled via SMOTE) |

### Feature Descriptions

| Feature | Type | Description |
|---------|------|-------------|
| Age | Numeric | Patient age in years |
| Gender | Categorical | Male / Female |
| Blood Pressure | Numeric | Systolic blood pressure (mmHg) |
| Cholesterol Level | Numeric | Total cholesterol (mg/dL) |
| Exercise Habits | Categorical | Low / Medium / High |
| Smoking | Categorical | Yes / No |
| Family Heart Disease | Categorical | Yes / No |
| Diabetes | Categorical | Yes / No |
| BMI | Numeric | Body Mass Index |
| High Blood Pressure | Categorical | Yes / No |
| Low HDL Cholesterol | Categorical | Yes / No |
| High LDL Cholesterol | Categorical | Yes / No |
| Alcohol Consumption | Categorical | Low / Medium / High |
| Stress Level | Categorical | Low / Medium / High |
| Sleep Hours | Numeric | Average hours per night |
| Sugar Consumption | Categorical | Low / Medium / High |
| Triglyceride Level | Numeric | Triglyceride level (mg/dL) |
| Fasting Blood Sugar | Numeric | Fasting blood sugar (mg/dL) |
| CRP Level | Numeric | C-Reactive Protein level |
| Homocysteine Level | Numeric | Homocysteine level (µmol/L) |

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
pip install -r requirements.txt
```

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/heart-disease-prediction.git
cd heart-disease-prediction

# Install dependencies
pip install -r requirements.txt
```

### Train Models

```bash
python src/train.py
```

This will:
1. Load and preprocess the dataset (encode target, handle missing values)
2. Apply StandardScaler normalization and SMOTE balancing
3. Train all 4 models with GridSearchCV hyperparameter tuning
4. Print a comparison table with Accuracy, F1-Score, Recall, Precision
5. Generate confusion matrix heatmaps and comparison bar chart
6. Save the best model, scaler, and feature names to `models/`

### Run CLI Prediction

```bash
python src/predict.py
```

Enter patient health indicators when prompted to get a heart disease risk prediction.

## 📁 Project Structure

```
heart-disease-prediction/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore rules
├── data/
│   └── heart_disease.csv      # Heart disease dataset
├── src/
│   ├── train.py               # Model training, evaluation & visualization
│   └── predict.py             # CLI prediction tool
├── models/                    # Saved model artifacts (git-ignored)
│   ├── best_model.pkl         # Best performing model
│   ├── scaler.pkl             # Fitted StandardScaler
│   ├── feature_names.pkl      # Feature column names
│   ├── logistic_regression.joblib
│   ├── svm.joblib
│   ├── decision_tree.joblib
│   └── random_forest.joblib
└── results/
    ├── confusion_matrices.png # Confusion matrix heatmaps (all models)
    └── model_comparison.png   # Performance comparison bar chart
```

## 🔧 Technical Details

### Preprocessing Pipeline
1. **Data Cleaning**: Strip whitespace from column names
2. **Target Encoding**: Yes → 1, No → 0
3. **Missing Values**: Median imputation (numeric), mode imputation (categorical)
4. **One-Hot Encoding**: All categorical features with `drop_first=True`
5. **Feature Scaling**: `StandardScaler` (zero mean, unit variance)
6. **Class Balancing**: SMOTE oversampling on training set only

### Hyperparameter Search Spaces

<details>
<summary>Click to expand</summary>

**Logistic Regression**
- `penalty`: l2
- `C`: [1, 10, 100]
- `solver`: [liblinear, saga]
- `class_weight`: balanced

**SVM**
- `C`: [0.1, 1, 10]
- `kernel`: [linear, rbf]
- `gamma`: [scale, auto]
- `class_weight`: balanced

**Random Forest**
- `n_estimators`: [100, 200]
- `max_depth`: [None, 5, 10]
- `min_samples_split`: [2, 5]
- `class_weight`: balanced

</details>

## 🛠️ Built With

- **Python 3.8+**
- **scikit-learn** — ML models, preprocessing, evaluation
- **imbalanced-learn** — SMOTE oversampling
- **pandas / numpy** — Data manipulation
- **matplotlib / seaborn** — Visualization
- **joblib** — Model serialization

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
