"""
ADRB2 Ligand Classifier - simple Streamlit application.

Run from the project root with:
    streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator


RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "logistic_regression_adrb2_coefficients.json"
)

MORGAN_RADIUS = 2
FINGERPRINT_BITS = 2048


@st.cache_resource
def load_model():
    """Load version-independent Logistic Regression model coefficients."""
    with MODEL_PATH.open("r", encoding="utf-8") as handle:
        artifact = json.load(handle)

    coefficients = np.asarray(artifact["coef"], dtype=np.float64)
    intercept = float(artifact["intercept"])
    classes = [str(label).upper() for label in artifact["classes"]]

    if len(coefficients) != FINGERPRINT_BITS:
        raise ValueError(
            f"Expected {FINGERPRINT_BITS} model coefficients, "
            f"but found {len(coefficients)}."
        )
    if len(classes) != 2:
        raise ValueError(
            f"Expected a binary classifier with 2 classes, found {classes}."
        )

    return {
        "coefficients": coefficients,
        "intercept": intercept,
        "classes": classes,
    }


def predict_probabilities(model_bundle, features):
    """Compute binary probabilities directly from Logistic Regression weights."""
    logit = float(
        features[0].astype(np.float64) @ model_bundle["coefficients"]
        + model_bundle["intercept"]
    )

    # Numerically stable sigmoid for the second class in classes_.
    if logit >= 0:
        positive_probability = 1.0 / (1.0 + np.exp(-logit))
    else:
        exp_logit = np.exp(logit)
        positive_probability = exp_logit / (1.0 + exp_logit)

    return np.array([1.0 - positive_probability, positive_probability])


@st.cache_resource
def get_fingerprint_generator():
    """Create the same Morgan fingerprint generator used during training."""
    return rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=FINGERPRINT_BITS,
    )


def smiles_to_fingerprint(smiles):
    """Convert a SMILES string into one 2048-element binary feature row."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None

    fingerprint = get_fingerprint_generator().GetFingerprint(molecule)
    if fingerprint is None:
        return None

    return np.asarray(list(fingerprint), dtype=np.uint8).reshape(1, -1)


st.set_page_config(
    page_title="ADRB2 Ligand Classifier",
    page_icon="🧪",
    layout="centered",
)

st.title("ADRB2 Ligand Classifier")
st.caption(
    "Enter a molecular SMILES string to get a model-based agonist/antagonist "
    "prediction for human ADRB2."
)

if not MODEL_PATH.exists():
    st.error(
        "The trained model file could not be found. Run "
        "`python src/train_models.py` from the project root first."
    )
    st.stop()

model = load_model()

smiles_input = st.text_area(
    "Enter molecular SMILES",
    placeholder="Enter SMILES string here...",
    height=110,
)

predict_clicked = st.button("Predict", type="primary")

if predict_clicked:
    cleaned_smiles = smiles_input.strip()

    if not cleaned_smiles:
        st.warning("Please enter a SMILES string first.")
    else:
        features = smiles_to_fingerprint(cleaned_smiles)

        if features is None:
            st.error(
                "RDKit could not parse this SMILES string. Please check the "
                "SMILES syntax and try again."
            )
        else:
            probabilities = predict_probabilities(model, features)
            class_names = model["classes"]
            best_index = int(np.argmax(probabilities))
            predicted_class = class_names[best_index]
            model_score = float(probabilities[best_index])

            if predicted_class == "AGONIST":
                display_class = "Agonist"
            elif predicted_class == "ANTAGONIST":
                display_class = "Antagonist"
            else:
                display_class = predicted_class

            st.subheader("PREDICTION")
            if display_class == "Agonist":
                st.success(f"Predicted class: **{display_class}**")
            else:
                st.info(f"Predicted class: **{display_class}**")
            st.metric(
                f"Model score for {display_class}",
                f"{model_score:.3f}",
            )
            st.caption(
                "This model score is the classifier's numerical output for the "
                "predicted class (on a 0-1 scale). It is not a guaranteed "
                "biological probability, potency, or experimental proof."
            )

st.markdown("---")
st.subheader("What this prediction means")
st.write(
    "The app converts your SMILES string into a 2048-bit Morgan fingerprint "
    "(radius 2) and passes it to a Logistic Regression model trained to "
    "distinguish ADRB2 agonists from antagonists. The predicted class is the "
    "model's best match to chemical patterns learned from the training data."
)

st.subheader("Important limitations")
st.markdown(
    "- The score is a **model score**, not a calibrated biological probability "
    "or evidence that the compound is truly active.\n"
    "- The model was trained on a small dataset (358 compounds; 286 for "
    "training) with labels derived from ChEMBL assay records.\n"
    "- It predicts only an agonist/antagonist class for ADRB2. It does not "
    "predict potency, efficacy, selectivity, toxicity, or clinical effects.\n"
    "- Predictions for molecules very different from the training compounds "
    "may be unreliable.\n"
    "- This is a research/educational prototype and must not be used for "
    "medical or clinical decisions."
)

with st.expander("Model and feature details"):
    st.write(
        "- **Model:** Logistic Regression\n"
        "- **Features:** Morgan fingerprint, radius 2, 2048 binary bits\n"
        "- **Training data:** 286 compounds (170 agonists, 116 antagonists)\n"
        "- **Split:** Scaffold-aware holdout test set of 72 compounds\n"
        "- **Model file:** `models/logistic_regression_adrb2_coefficients.json`"
    )
