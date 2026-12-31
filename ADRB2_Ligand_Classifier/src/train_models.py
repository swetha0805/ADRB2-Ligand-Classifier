"""
Train and compare Logistic Regression and Random Forest on the same split.

Inputs:
    data/processed/train.csv
    data/processed/test.csv

Outputs:
    data/processed/model_comparison.csv
    models/logistic_regression_adrb2.joblib
    models/random_forest_adrb2.joblib
    models/logistic_regression_adrb2_coefficients.json

Evaluation:
- Accuracy
- Per-class precision, recall, and F1-score for AGONIST and ANTAGONIST
- Macro-averaged precision, recall, and F1-score
- Confusion matrix for each model

Run from the project root with:
    python src/train_models.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"
COMPARISON_PATH = (
    PROJECT_ROOT / "data" / "processed" / "model_comparison.csv"
)
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILES = {
    "Logistic Regression": "logistic_regression_adrb2.joblib",
    "Random Forest": "random_forest_adrb2.joblib",
}
LOGISTIC_COEFFICIENTS_PATH = (
    MODELS_DIR / "logistic_regression_adrb2_coefficients.json"
)

RANDOM_SEED = 42
LABELS = ["AGONIST", "ANTAGONIST"]
FINGERPRINT_PREFIX = "morgan_bit_"
EXPECTED_FEATURES = 2048


def load_split(path, split_name):
    """Read a train/test CSV and validate label and fingerprint columns."""
    if not path.exists():
        sys.exit(f"{split_name} file not found: {path}")

    data = pd.read_csv(path, encoding="utf-8-sig")
    columns = list(data.columns)

    if "label" not in columns:
        sys.exit(f"The {split_name} file has no 'label' column.")

    feature_columns = [
        column for column in columns if str(column).startswith(FINGERPRINT_PREFIX)
    ]
    if len(feature_columns) != EXPECTED_FEATURES:
        sys.exit(
            f"Expected {EXPECTED_FEATURES} fingerprint feature columns in "
            f"{split_name}, but found {len(feature_columns)}."
        )

    labels = data["label"].fillna("").astype(str).str.strip().str.upper()
    unexpected_labels = sorted(set(labels) - set(LABELS))
    if unexpected_labels:
        sys.exit(
            f"Unexpected label(s) in {split_name}: {unexpected_labels}. "
            f"Expected only {LABELS}."
        )

    if data[feature_columns].isna().any().any():
        sys.exit(f"Missing values found in fingerprint features of {split_name}.")

    data = data.copy()
    data["label"] = labels
    return data, feature_columns


def evaluate_model(model_name, model, x_train, y_train, x_test, y_test):
    """Fit a model and return its evaluation dictionary."""
    print()
    print("=" * 72)
    print(f"Training {model_name}...")
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=LABELS,
        average=None,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )
    confusion = confusion_matrix(y_test, predictions, labels=LABELS)

    print(f"{model_name} evaluation on the test set")
    print("-" * 72)
    print(f"Accuracy: {accuracy:.4f}")
    print()
    print("Per-class metrics:")
    print(
        f"{'Class':<14} {'Precision':>10} {'Recall':>10} "
        f"{'F1-score':>10} {'Support':>8}"
    )
    for index, label in enumerate(LABELS):
        print(
            f"{label:<14} {precision[index]:>10.4f} {recall[index]:>10.4f} "
            f"{f1[index]:>10.4f} {int(support[index]):>8}"
        )
    print(
        f"{'Macro avg':<14} {macro_precision:>10.4f} "
        f"{macro_recall:>10.4f} {macro_f1:>10.4f} "
        f"{int(sum(support)):>8}"
    )
    print()
    print("Confusion matrix (rows = actual, columns = predicted):")
    confusion_table = pd.DataFrame(
        confusion,
        index=[f"Actual {label}" for label in LABELS],
        columns=[f"Predicted {label}" for label in LABELS],
    )
    print(confusion_table.to_string())

    result = {
        "model": model_name,
        "accuracy": accuracy,
        "precision_agonist": precision[0],
        "recall_agonist": recall[0],
        "f1_agonist": f1[0],
        "precision_antagonist": precision[1],
        "recall_antagonist": recall[1],
        "f1_antagonist": f1[1],
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }

    print()
    print("Confusion matrix values:")
    print(
        f"  True AGONIST predicted AGONIST       : {confusion[0, 0]}"
    )
    print(
        f"  True AGONIST predicted ANTAGONIST    : {confusion[0, 1]}"
    )
    print(
        f"  True ANTAGONIST predicted AGONIST    : {confusion[1, 0]}"
    )
    print(
        f"  True ANTAGONIST predicted ANTAGONIST : {confusion[1, 1]}"
    )

    return result


def main():
    print("Loading train and test datasets...")
    train_data, train_features = load_split(TRAIN_PATH, "training")
    test_data, test_features = load_split(TEST_PATH, "test")

    if train_features != test_features:
        sys.exit(
            "Training and test fingerprint feature columns do not match "
            "in name or order."
        )

    print(f"Training compounds: {len(train_data)}")
    print(f"Test compounds    : {len(test_data)}")
    print(
        "Training labels: "
        + ", ".join(
            f"{label}={count}"
            for label, count in train_data["label"].value_counts().items()
        )
    )
    print(
        "Test labels: "
        + ", ".join(
            f"{label}={count}"
            for label, count in test_data["label"].value_counts().items()
        )
    )
    print(f"Feature columns: {len(train_features)} Morgan fingerprint bits")

    x_train = train_data[train_features].to_numpy(dtype=np.uint8)
    y_train = train_data["label"].to_numpy()
    x_test = test_data[test_features].to_numpy(dtype=np.uint8)
    y_test = test_data["label"].to_numpy()

    # Fixed random seeds keep the models reproducible.
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=5000,
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    results = []
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    saved_model_paths = []

    for model_name, model in models.items():
        results.append(
            evaluate_model(
                model_name,
                model,
                x_train,
                y_train,
                x_test,
                y_test,
            )
        )
        model_path = MODELS_DIR / MODEL_FILES[model_name]
        joblib.dump(model, model_path)
        saved_model_paths.append((model_name, model_path))

    # Save Logistic Regression coefficients in a version-independent JSON
    # format. This lets the Streamlit app run even when Streamlit and the
    # training script use different scikit-learn versions.
    logistic_model = models["Logistic Regression"]
    coefficient_artifact = {
        "model_type": "LogisticRegression",
        "classes": [str(label) for label in logistic_model.classes_],
        "intercept": float(logistic_model.intercept_[0]),
        "coef": [float(value) for value in logistic_model.coef_[0]],
        "feature_columns": train_features,
        "morgan_radius": 2,
        "fingerprint_bits": len(train_features),
    }
    with LOGISTIC_COEFFICIENTS_PATH.open("w", encoding="utf-8") as handle:
        json.dump(coefficient_artifact, handle, indent=2)

    comparison = pd.DataFrame(results)
    comparison.to_csv(COMPARISON_PATH, index=False)

    print()
    print("=" * 72)
    print("MODEL COMPARISON ON THE SAME TEST SET")
    print("=" * 72)
    display_columns = [
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "f1_agonist",
        "f1_antagonist",
    ]
    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print()
    print(f"Full comparison metrics saved to: {COMPARISON_PATH}")
    print("Saved trained model files:")
    for model_name, model_path in saved_model_paths:
        print(f"  {model_name}: {model_path}")
    print(f"Logistic Regression coefficients: {LOGISTIC_COEFFICIENTS_PATH}")
    print("No further model training or tuning was performed.")


if __name__ == "__main__":
    main()
