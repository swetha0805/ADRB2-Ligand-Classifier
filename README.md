# **Project Overview**

The ADRB2 Ligand Classifier is a project that aims to classify small molecules as either agonists or antagonists of the human beta-2 adrenergic receptor (ADRB2). It was built with the assistance of OpenCode AI

The project uses chemical structures represented as SMILES strings, molecular fingerprints generated with RDKit, and traditional machine-learning algorithms to make predictions.

The streamlit web application allows users to enter a SMILES string and receive a predicted ligand class.

Streamlit app url: https://adrb2-ligand-classifier-dtu8psxryhsusrqdbnksgj.streamlit.app/

**Note: Predictions are computational estimates and do not show experimental confirmation of biological activity.**

# **Scientific Background**

The beta-2 adrenergic receptor (ADRB2) is a G-protein-coupled receptor involved in physiological processes such as airway smooth muscle relaxation.

Two important types of ligands are:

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
