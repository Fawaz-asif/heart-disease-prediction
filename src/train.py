"""
Heart Disease Prediction — Model Training & Evaluation
=======================================================
Trains and compares 4 ML models (Logistic Regression, SVM, Decision Tree,
Random Forest) on a heart disease dataset using GridSearchCV hyperparameter
tuning, SMOTE for class balancing, and visualizations.

Usage:
    python src/train.py
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)
from imblearn.over_sampling import SMOTE


def load_and_preprocess(filepath: str) -> tuple:
    """Load dataset, encode target, handle missing values.

    Args:
        filepath: Path to the heart_disease.csv file.

    Returns:
        Tuple of (X, y) — features DataFrame and target Series.
    """
    df = pd.read_csv(filepath)
    df.columns = df.columns.str.strip()

    print(f"Dataset shape: {df.shape}")
    print(f"\nTarget distribution:\n{df['Status'].value_counts()}\n")

    # Encode target: Yes (has heart disease) → 1, No → 0
    df["Status"] = df["Status"].map({"Yes": 1, "No": 0})

    # Handle missing values
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = df.select_dtypes(include=["object"]).columns

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # One-hot encode categorical features
    if len(cat_cols) > 0:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    X = df.drop("Status", axis=1)
    y = df["Status"]

    return X, y


def train_models(X_train, y_train):
    """Train 4 ML models with hyperparameter tuning.

    Args:
        X_train: Training features (after SMOTE resampling).
        y_train: Training labels (after SMOTE resampling).

    Returns:
        Dictionary mapping model names to fitted model objects.
    """
    models = {}

    # --- Logistic Regression ---
    print("Training Logistic Regression...")
    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=1000),
        param_grid={
            "penalty": ["l2"],
            "C": [1, 10, 100],
            "solver": ["liblinear", "saga"],
            "class_weight": ["balanced"]
        },
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    lr_grid.fit(X_train, y_train)
    models["Logistic Regression"] = lr_grid.best_estimator_
    print(f"  Best params: {lr_grid.best_params_}")

    # --- SVM ---
    print("Training SVM...")
    svm_grid = GridSearchCV(
        SVC(),
        param_grid={
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"],
            "class_weight": ["balanced"]
        },
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    svm_grid.fit(X_train, y_train)
    models["SVM"] = svm_grid.best_estimator_
    print(f"  Best params: {svm_grid.best_params_}")

    # --- Decision Tree ---
    print("Training Decision Tree...")
    dt_model = DecisionTreeClassifier(
        class_weight="balanced", max_depth=5, random_state=42
    )
    dt_model.fit(X_train, y_train)
    models["Decision Tree"] = dt_model

    # --- Random Forest ---
    print("Training Random Forest...")
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid={
            "n_estimators": [100, 200],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5],
            "class_weight": ["balanced"]
        },
        cv=5, scoring="f1", n_jobs=-1, verbose=0
    )
    rf_grid.fit(X_train, y_train)
    models["Random Forest"] = rf_grid.best_estimator_
    print(f"  Best params: {rf_grid.best_params_}")

    return models


def evaluate_models(models: dict, X_test, y_test, results_dir: str) -> pd.DataFrame:
    """Evaluate all models, print comparison, and save visualizations.

    Args:
        models: Dictionary of model name → fitted model.
        X_test: Test features.
        y_test: Test labels.
        results_dir: Directory to save result visualizations.

    Returns:
        DataFrame with metrics for each model.
    """
    results = []

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)
    print(f"{'Model':<22}{'Accuracy':<12}{'F1-Score':<12}{'Recall':<12}{'Precision':<12}")
    print("-" * 65)

    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)

        print(f"{name:<22}{acc:<12.4f}{f1:<12.4f}{rec:<12.4f}{prec:<12.4f}")
        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "F1-Score": round(f1, 4),
            "Recall": round(rec, 4),
            "Precision": round(prec, 4)
        })

    print("=" * 65)

    # Print detailed reports
    for name, model in models.items():
        y_pred = model.predict(X_test)
        print(f"\n{name} — Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

    # Save confusion matrix heatmaps
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (name, model) in zip(axes.flatten(), models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Disease", "Disease"],
                    yticklabels=["No Disease", "Disease"])
        ax.set_title(f"{name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrices.png"), dpi=150)
    plt.close()
    print(f"\n📊 Confusion matrices saved to results/confusion_matrices.png")

    # Save comparison bar chart
    df_metrics = pd.DataFrame(results)
    df_metrics.set_index("Model", inplace=True)
    ax = df_metrics.plot(kind="bar", figsize=(10, 6), rot=0)
    ax.set_title("Model Comparison — Heart Disease Prediction", fontsize=14, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "model_comparison.png"), dpi=150)
    plt.close()
    print(f"📊 Model comparison chart saved to results/model_comparison.png")

    return pd.DataFrame(results)


def main():
    """Main training pipeline."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, "data", "heart_disease.csv")
    results_dir = os.path.join(project_root, "results")
    models_dir = os.path.join(project_root, "models")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        sys.exit(1)

    # 1. Load and preprocess
    X, y = load_and_preprocess(data_path)

    # 2. Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=43, stratify=y
    )

    # 3. Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Apply SMOTE to balance classes (on training data only)
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    print(f"After SMOTE — Training samples: {len(X_train_res)}")

    # 5. Train models
    models = train_models(X_train_res, y_train_res)

    # 6. Evaluate and visualize
    metrics_df = evaluate_models(models, X_test_scaled, y_test, results_dir)

    # 7. Save best model and scaler
    best_model_name = metrics_df.loc[metrics_df["F1-Score"].idxmax(), "Model"]
    best_model = models[best_model_name]

    joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(X.columns.tolist(), os.path.join(models_dir, "feature_names.pkl"))

    # Also save all models individually
    for name, model in models.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(models_dir, f"{safe_name}.joblib"))

    print(f"\n✅ Best model ({best_model_name}) saved to models/best_model.pkl")
    print(f"✅ All models saved to models/ directory")
    print(f"✅ Scaler saved to models/scaler.pkl")


if __name__ == "__main__":
    main()
