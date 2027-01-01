# **Project Overview**

The ADRB2 Ligand Classifier is a project that aims to classify small molecules as either agonists or antagonists of the human beta-2 adrenergic receptor (ADRB2). It was built with the assistance of OpenCode AI

The project uses chemical structures represented as SMILES strings, molecular fingerprints generated with RDKit, and traditional machine-learning algorithms to make predictions.

The streamlit web application allows users to enter a SMILES string and receive a predicted ligand class.

Streamlit app url: https://adrb2-ligand-classifier-dtu8psxryhsusrqdbnksgj.streamlit.app/

**Note: Predictions are computational estimates and do not show experimental confirmation of biological activity.**

# **Scientific Background**

The beta-2 adrenergic receptor (ADRB2) is a G-protein-coupled receptor involved in physiological processes such as airway smooth muscle relaxation and cardiovascular regulation.

Two important types of ligands(signalling molecules) are:

Agonists: Compounds that activate the receptor.

Antagonists: Compounds that block or inhibit receptor activation.

Distinguishing between these ligand classes is useful for studying receptor pharmacology and exploring structure–activity relationships.

# **Project Objective**

The objective is to develop a machine-learning classifier that predicts whether a chemical compound belongs to the agonist or antagonist class for human ADRB2.

The project focuses on:

- Collecting ADRB2-related bioactivity data.

- Cleaning and organizing chemical compound data.

- Preparing agonist and antagonist labels.

- Converting SMILES strings into molecular fingerprints.

- Training and evaluating machine-learning models.

- Building an interactive Streamlit prediction application.

# **Dataset**
The dataset was obtained from ChEMBL, a database of bioactive molecules and their associated biological activity information. Only entries with explicit agonist or antagonist action-type labels were selected. 

## **Data Processing and Feature Engineering**
After cleaning and filtering, the final dataset included 213 agonists and 145 antagonists, where each molecule contained a compound identifier, SMILES string and a label. 

Chemical structures were represented using SMILES (Simplified Molecular Input Line Entry System).

RDKit was used to validate chemical structures and generate Morgan fingerprints.

# **Machine-Learning Models**

Two traditional machine-learning algorithms were trained and evaluated:

1) Logistic Regression
2) Random Forest Classifier

A scaffold-aware train/test split was used to reduce the possibility of structurally similar compounds appearing in both datasets.

# **Model Accuracy**
The models were evaluated using accuracy, precision, recall, F1-score, and confusion matrices. Logistic Regression performed better on this split, so it was selected as the model for this evaluation. It is important to note that the test set contains only 72 compounds and requires further scientific validation before being treated as reliable estimates of biological classification performance.

# **How to Run the Project**

## **1. Clone the repository**
```git clone https://github.com/swetha0805/ADRB2-Ligand-Classifier.git ```

## **2. Navigate to the project folder**
```cd ADRB2-Ligand-Classifier```

## **3. Install dependencies**
```pip install -r requirements.txt```

## **4. Launch the Streamlit application**
```streamlit run app.py```

# **Limitations**

This project has several limitations:

- The dataset is relatively small, containing 358 unique compounds.

- The classifier only distinguishes between agonist and antagonist classes, without diving further into the types.

- The model does not predict clinical effectiveness, drug safety, or therapeutic suitability.

- A predicted class does not confirm that a compound experimentally activates or blocks ADRB2.

- The displayed model score is not necessarily a calibrated probability.

- Additional external validation is needed to assess generalization to new chemical structures.
