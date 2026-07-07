"""
Heart Disease Prediction — CLI Inference Tool
==============================================
Loads the trained model and scaler, then accepts user input
to predict whether a patient is at risk of heart disease.

Usage:
    python src/predict.py
"""

import os
import sys
import pandas as pd
import joblib


def load_artifacts():
    """Load the trained model, scaler, and feature names."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(project_root, "models")

    try:
        model = joblib.load(os.path.join(models_dir, "best_model.pkl"))
        scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
        feature_names = joblib.load(os.path.join(models_dir, "feature_names.pkl"))
        return model, scaler, feature_names
    except FileNotFoundError:
        print("❌ Model files not found. Please run train.py first.")
        print("   Usage: python src/train.py")
        sys.exit(1)


def get_user_input(feature_names: list) -> list:
    """Collect input from the user for each feature."""
    print("\n❤️ Heart Disease Prediction System")
    print("=" * 45)
    print("Enter the following patient details:\n")

    user_data = []
    for feature in feature_names:
        while True:
            try:
                val = float(input(f"  {feature}: "))
                user_data.append(val)
                break
            except ValueError:
                print("  ❌ Invalid input. Please enter a numeric value.")

    return user_data


def predict(model, scaler, feature_names: list, user_data: list) -> str:
    """Run prediction on user-provided data."""
    user_df = pd.DataFrame([user_data], columns=feature_names)
    user_scaled = scaler.transform(user_df)
    prediction = model.predict(user_scaled)[0]

    label_map = {0: "No Heart Disease Detected", 1: "Heart Disease Risk Detected"}
    return label_map[prediction]


def main():
    """Main prediction loop."""
    model, scaler, feature_names = load_artifacts()

    while True:
        user_data = get_user_input(feature_names)
        result = predict(model, scaler, feature_names, user_data)

        print(f"\n{'=' * 45}")
        print(f"❤️ Prediction: {result}")
        print(f"{'=' * 45}\n")

        again = input("Run another prediction? (y/n): ").strip().lower()
        if again != "y":
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()
