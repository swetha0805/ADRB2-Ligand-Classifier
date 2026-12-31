"""
Generate Morgan fingerprints for the compound-level ADRB2 dataset.

Input:
    data/processed/adrb2_compound_level.csv

Output:
    data/processed/adrb2_fingerprints.csv

What this script does:
1. Reads the compound-level CSV with pandas.
2. Finds the molecule ChEMBL ID, SMILES, and label columns.
3. Parses each SMILES with RDKit.
4. Generates a Morgan fingerprint with radius=2 and 2048 bits.
5. Converts each fingerprint into 2048 binary features (0 or 1).
6. Keeps the molecule ChEMBL ID, SMILES, and label beside the features.
7. Reports every invalid structure and stops without writing a partial file,
   so failed compounds are never silently discarded.

About Morgan fingerprints:
A Morgan fingerprint describes the local chemical environments around each
atom in a molecule. With radius=2, it looks up to two bonds outward from each
atom. A 2048-bit fingerprint records which of 2048 possible chemical
environments are present: 1 means present, 0 means absent. This turns each
molecule into a fixed-length numerical vector that a machine-learning model
can use as input features.

Run from the project root with:
    python src/generate_fingerprints.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator


# RDKit prints warnings for every invalid SMILES. We report invalid structures
# ourselves with their compound IDs, so keep the console output clean.
RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# File paths and settings
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "adrb2_compound_level.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "adrb2_fingerprints.csv"

MORGAN_RADIUS = 2
FINGERPRINT_BITS = 2048

METADATA_COLUMNS = ["molecule_chembl_id", "smiles", "label"]
BIT_COLUMNS = [f"morgan_bit_{index:04d}" for index in range(FINGERPRINT_BITS)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def find_column(columns, candidates, description):
    """Find a column by exact name first, then by case-insensitive match."""
    for candidate in candidates:
        if candidate in columns:
            return candidate

    lowercase_columns = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        match = lowercase_columns.get(candidate.strip().lower())
        if match is not None:
            return match

    raise ValueError(
        f"Could not identify the {description} column. "
        f"Looked for: {', '.join(candidates)}. Found columns: {list(columns)}"
    )


def generate_fingerprint(smiles, generator):
    """Return a 2048-element binary NumPy array, or None if parsing fails."""
    smiles = (smiles or "").strip()
    if not smiles:
        return None

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None

    fingerprint = generator.GetFingerprint(molecule)
    if fingerprint is None or fingerprint.GetNumBits() != FINGERPRINT_BITS:
        return None

    # Iterating over an RDKit bit vector gives one 0/1 value per bit.
    return np.asarray(list(fingerprint), dtype=np.uint8)


def main():
    if not INPUT_PATH.exists():
        sys.exit(f"Input file not found: {INPUT_PATH}")

    # ------------------------------------------------------------------
    # Step 1: Read the compound-level CSV using pandas.
    # ------------------------------------------------------------------
    data = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
    columns = list(data.columns)
    print(f"Input file: {INPUT_PATH}")
    print(f"Columns found in input CSV: {columns}")

    # ------------------------------------------------------------------
    # Step 2: Identify the exact ID, SMILES, and label columns.
    # ------------------------------------------------------------------
    try:
        id_column = find_column(
            columns,
            ["molecule_chembl_id", "1. molecule_chembl_id", "Molecule ChEMBL ID"],
            "molecule ChEMBL ID",
        )
        smiles_column = find_column(
            columns,
            ["smiles", "Smiles", "SMILES"],
            "SMILES",
        )
        label_column = find_column(
            columns,
            ["label", "Action Type", "action_type", "final_label"],
            "label",
        )
    except ValueError as error:
        sys.exit(str(error))

    print(f"Using molecule ChEMBL ID column: {id_column}")
    print(f"Using SMILES column: {smiles_column}")
    print(f"Using label column: {label_column}")

    number_of_input_compounds = len(data)

    # ------------------------------------------------------------------
    # Steps 3-5: Parse SMILES with RDKit and create Morgan fingerprints.
    # ------------------------------------------------------------------
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS,
        fpSize=FINGERPRINT_BITS,
    )

    fingerprint_rows = []
    metadata_rows = []
    failures = []

    for row_number, row in data.iterrows():
        compound_id = str(row[id_column]).strip()
        smiles = str(row[smiles_column]).strip() if pd.notna(row[smiles_column]) else ""
        label = str(row[label_column]).strip() if pd.notna(row[label_column]) else ""

        fingerprint = generate_fingerprint(smiles, generator)
        if fingerprint is None:
            failures.append(
                {
                    "csv_row": row_number + 2,  # +2 accounts for header row
                    "compound_id": compound_id,
                    "label": label,
                    "smiles": smiles,
                }
            )
            continue

        metadata_rows.append(
            {
                "molecule_chembl_id": compound_id,
                "smiles": smiles,
                "label": label,
            }
        )
        fingerprint_rows.append(fingerprint)

    number_successful = len(fingerprint_rows)
    number_failed = len(failures)

    # ------------------------------------------------------------------
    # Report invalid structures clearly. If any exist, stop before saving
    # so that no compound is silently dropped from the output dataset.
    # ------------------------------------------------------------------
    print()
    print("FINGERPRINT GENERATION SUMMARY")
    print("-" * 48)
    print(f"Number of input compounds: {number_of_input_compounds}")
    print(f"Number of successfully generated fingerprints: {number_successful}")
    print(f"Number of failed structures: {number_failed}")
    print(f"Fingerprint dimensions: {FINGERPRINT_BITS} bits per molecule")
    print(f"Morgan fingerprint radius: {MORGAN_RADIUS}")

    if failures:
        print()
        print("FAILED STRUCTURES (not silently discarded):")
        for failure in failures:
            print(
                f"  CSV row {failure['csv_row']} | "
                f"ID={failure['compound_id']} | "
                f"label={failure['label']} | "
                f"SMILES={failure['smiles']!r}"
            )
        sys.exit(
            "Stopped because one or more SMILES could not be processed. "
            "No partial fingerprint file was written."
        )

    # ------------------------------------------------------------------
    # Step 6: Build the output table with metadata plus 2048 binary bits.
    # ------------------------------------------------------------------
    metadata_frame = pd.DataFrame(metadata_rows, columns=METADATA_COLUMNS)
    fingerprint_matrix = np.vstack(fingerprint_rows)
    fingerprint_frame = pd.DataFrame(fingerprint_matrix, columns=BIT_COLUMNS)
    output_frame = pd.concat([metadata_frame, fingerprint_frame], axis=1)

    # Sanity check: every fingerprint feature must be binary (0 or 1).
    if not np.isin(fingerprint_matrix, [0, 1]).all():
        sys.exit("Internal check failed: fingerprint matrix contains non-binary values.")

    # ------------------------------------------------------------------
    # Step 7: Save the fingerprint dataset.
    # ------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(OUTPUT_PATH, index=False)

    labels = output_frame["label"].str.strip().str.upper()
    number_of_agonists = int((labels == "AGONIST").sum())
    number_of_antagonists = int((labels == "ANTAGONIST").sum())

    print()
    print("FINAL SUMMARY")
    print("-" * 48)
    print(f"Number of input compounds: {number_of_input_compounds}")
    print(f"Number of successfully generated fingerprints: {number_successful}")
    print(f"Number of failed structures: {number_failed}")
    print(f"Number of agonists: {number_of_agonists}")
    print(f"Number of antagonists: {number_of_antagonists}")
    print(
        "Fingerprint dimensions: "
        f"{FINGERPRINT_BITS} bits "
        f"({number_successful} compounds x {FINGERPRINT_BITS} features)"
    )
    print(f"Saved fingerprint dataset to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
