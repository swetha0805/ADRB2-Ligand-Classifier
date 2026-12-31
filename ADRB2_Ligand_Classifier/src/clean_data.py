"""
Clean the raw ADRB2 ligand dataset.

What this script does:
1. Keeps records for the human ADRB2 target (ChEMBL ID CHEMBL210).
2. Keeps only rows whose Action Type is exactly AGONIST or ANTAGONIST.
3. Removes rows with a missing or empty SMILES string.
4. Uses RDKit to check that each SMILES string can be parsed as a molecule.
5. Reports duplicate molecule ChEMBL IDs in the filtered records.
6. Finds compounds that have both AGONIST and ANTAGONIST records and excludes
   all records for those conflicting compounds.
7. Saves the cleaned dataset with its original columns, including assay IDs,
   assay descriptions, measurements, and source references.

Run from the project root with:
    python src/clean_data.py
"""

import csv
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

try:
    from rdkit import Chem, RDLogger
except ImportError:
    sys.exit(
        "RDKit is required. Install it with: python -m pip install rdkit"
    )

# RDKit prints warnings for every invalid SMILES by default. We handle invalid
# SMILES explicitly, so keep the console output clean.
RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# File paths and settings
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "combined_adrb2_data.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "adrb2_cleaned.csv"

TARGET_CHEMBL_ID = "CHEMBL210"
HUMAN_NAMES = {"homo sapiens", "human"}
ALLOWED_ACTION_TYPES = {"AGONIST", "ANTAGONIST"}

# The raw CSV has a literal "1. " prefix in its first header name.
MOLECULE_ID_COLUMN_CANDIDATES = (
    "1. molecule_chembl_id",
    "molecule_chembl_id",
)

REQUIRED_COLUMNS = [
    "Action Type",
    "Smiles",
    "Target ChEMBL ID_bio",
    "Target ChEMBL ID_assay",
    "Target Organism",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def clean_text(value):
    """Return a trimmed string and turn None into an empty string."""
    return (value or "").strip()


def find_molecule_id_column(columns):
    """Find the molecule ChEMBL ID column despite the header prefix quirk."""
    for candidate in MOLECULE_ID_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    raise ValueError(
        "Could not find a molecule ChEMBL ID column. Expected one of: "
        + ", ".join(MOLECULE_ID_COLUMN_CANDIDATES)
    )


def is_human_adrb2_record(row):
    """Return True when the row describes human ADRB2 (CHEMBL210)."""
    target_ids = [
        clean_text(row.get("Target ChEMBL ID_bio")),
        clean_text(row.get("Target ChEMBL ID_assay")),
    ]
    # Ignore empty target columns, but every provided target ID must be CHEMBL210.
    provided_target_ids = [target_id for target_id in target_ids if target_id]
    target_ok = (
        bool(provided_target_ids)
        and all(target_id == TARGET_CHEMBL_ID for target_id in provided_target_ids)
    )

    target_organism = clean_text(row.get("Target Organism")).lower()
    human_ok = target_organism in HUMAN_NAMES
    return target_ok and human_ok


def has_valid_smiles(smiles):
    """Use RDKit to check that a SMILES string parses as a real molecule."""
    if not smiles:
        return False
    molecule = Chem.MolFromSmiles(smiles)
    return molecule is not None and molecule.GetNumAtoms() > 0


def read_csv(csv_path):
    """Read the CSV and return its column names and rows."""
    if not csv_path.exists():
        sys.exit(f"Input file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            sys.exit(f"The CSV file has no header row: {csv_path}")
        columns = list(reader.fieldnames)
        rows = list(reader)

    # A row with extra fields gets the key None from csv.DictReader.
    malformed_rows = [index + 2 for index, row in enumerate(rows) if None in row]
    if malformed_rows:
        preview = ", ".join(str(line) for line in malformed_rows[:5])
        sys.exit(
            f"Found {len(malformed_rows)} row(s) with extra fields "
            f"(CSV line numbers: {preview})."
        )

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in columns]
    if missing_columns:
        sys.exit("Missing required column(s): " + ", ".join(missing_columns))

    find_molecule_id_column(columns)  # fail early if the ID column is absent
    return columns, rows


def print_wrapped_list(title, items, width=88):
    """Print a labeled, wrapped list of strings."""
    if not items:
        print(f"{title}: none")
        return
    print(f"{title}: {len(items)}")
    body = ", ".join(items)
    for line in textwrap.wrap(body, width=width):
        print("  " + line)


def main():
    columns, rows = read_csv(RAW_DATA_PATH)
    molecule_id_column = find_molecule_id_column(columns)

    total_before = len(rows)
    print(f"Records before cleaning: {total_before}")

    # ------------------------------------------------------------------
    # Step 1: Keep only human ADRB2 (target CHEMBL210) records.
    # ------------------------------------------------------------------
    target_rows = [row for row in rows if is_human_adrb2_record(row)]
    print(
        "After target filter (human ADRB2 / CHEMBL210): "
        f"{len(target_rows)} records "
        f"(removed {total_before - len(target_rows)})"
    )

    # ------------------------------------------------------------------
    # Step 2: Keep only explicit AGONIST and ANTAGONIST records.
    # Other labels (for example PARTIAL AGONIST, INVERSE AGONIST, blank)
    # are removed rather than guessed or converted.
    # ------------------------------------------------------------------
    action_rows = [
        row
        for row in target_rows
        if clean_text(row.get("Action Type")).upper() in ALLOWED_ACTION_TYPES
    ]
    print(
        "After keeping only explicit AGONIST/ANTAGONIST records: "
        f"{len(action_rows)} records "
        f"(removed {len(target_rows) - len(action_rows)})"
    )

    # ------------------------------------------------------------------
    # Step 3: Remove rows with missing or empty SMILES.
    # ------------------------------------------------------------------
    smiles_rows = [
        row for row in action_rows if clean_text(row.get("Smiles")) != ""
    ]
    print(
        "After removing missing/empty SMILES: "
        f"{len(smiles_rows)} records "
        f"(removed {len(action_rows) - len(smiles_rows)})"
    )

    # ------------------------------------------------------------------
    # Step 4: Use RDKit to check SMILES can be parsed as molecules.
    # The original SMILES text is kept unchanged.
    # ------------------------------------------------------------------
    valid_rows = []
    invalid_smiles_records = []
    for row in smiles_rows:
        smiles = clean_text(row.get("Smiles"))
        if has_valid_smiles(smiles):
            valid_rows.append(row)
        else:
            invalid_smiles_records.append(
                (clean_text(row.get(molecule_id_column)), smiles)
            )

    print(
        "After RDKit SMILES validation: "
        f"{len(valid_rows)} records "
        f"(removed {len(invalid_smiles_records)} invalid SMILES)"
    )
    if invalid_smiles_records:
        for molecule_id, smiles in invalid_smiles_records:
            print(f"  Invalid SMILES for {molecule_id}: {smiles}")

    # ------------------------------------------------------------------
    # Step 5: Identify duplicate molecule ChEMBL IDs.
    # Duplicate IDs are reported, not automatically deleted, because the
    # repeated rows can contain different measurements or references.
    # ------------------------------------------------------------------
    molecule_counts = Counter(
        clean_text(row.get(molecule_id_column)) for row in valid_rows
    )
    duplicate_counts = {
        molecule_id: count
        for molecule_id, count in molecule_counts.items()
        if molecule_id and count > 1
    }
    duplicate_rows = sum(duplicate_counts.values())
    duplicate_extra_rows = sum(count - 1 for count in duplicate_counts.values())

    print(
        "Duplicate molecule ChEMBL IDs (appear more than once): "
        f"{len(duplicate_counts)} IDs across {duplicate_rows} records "
        f"({duplicate_extra_rows} repeated rows beyond the first occurrence)"
    )
    duplicate_list = [
        f"{molecule_id} ({count})"
        for molecule_id, count in sorted(
            duplicate_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    print_wrapped_list("Duplicate molecule ChEMBL IDs and record counts", duplicate_list)

    # ------------------------------------------------------------------
    # Step 6: Find conflicting compounds and exclude all their records.
    # A conflict means the same molecule ChEMBL ID has BOTH an AGONIST
    # record and an ANTAGONIST record in the filtered data.
    # ------------------------------------------------------------------
    labels_by_molecule = defaultdict(set)
    records_by_molecule = defaultdict(list)
    for row in valid_rows:
        molecule_id = clean_text(row.get(molecule_id_column))
        action = clean_text(row.get("Action Type")).upper()
        labels_by_molecule[molecule_id].add(action)
        records_by_molecule[molecule_id].append(row)

    conflicting_ids = {
        molecule_id
        for molecule_id, labels in labels_by_molecule.items()
        if {"AGONIST", "ANTAGONIST"}.issubset(labels)
    }

    clean_rows = [
        row
        for row in valid_rows
        if clean_text(row.get(molecule_id_column)) not in conflicting_ids
    ]

    print(
        "Compounds with conflicting AGONIST and ANTAGONIST labels: "
        f"{len(conflicting_ids)}"
    )
    for molecule_id in sorted(conflicting_ids):
        label_counts = Counter(
            clean_text(row.get("Action Type")).upper()
            for row in records_by_molecule[molecule_id]
        )
        print(
            f"  {molecule_id}: AGONIST={label_counts['AGONIST']}, "
            f"ANTAGONIST={label_counts['ANTAGONIST']} "
            f"(all {sum(label_counts.values())} records excluded)"
        )

    print(
        "Records after excluding conflicting compounds: "
        f"{len(clean_rows)} "
        f"(removed {len(valid_rows) - len(clean_rows)})"
    )

    # ------------------------------------------------------------------
    # Step 7: Save the cleaned dataset with all original columns.
    # ------------------------------------------------------------------
    CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CLEANED_DATA_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(clean_rows)

    print()
    print("=" * 48)
    print("CLEANING SUMMARY")
    print("=" * 48)

    final_action_counts = Counter(
        clean_text(row.get("Action Type")).upper() for row in clean_rows
    )
    final_molecule_counts = Counter(
        clean_text(row.get(molecule_id_column)) for row in clean_rows
    )

    print(f"Records before cleaning: {total_before}")
    print(f"Records after cleaning: {len(clean_rows)}")
    print(f"Unique molecule ChEMBL IDs after cleaning: {len(final_molecule_counts)}")
    print(f"Agonists after cleaning: {final_action_counts['AGONIST']}")
    print(f"Antagonists after cleaning: {final_action_counts['ANTAGONIST']}")
    print(f"Cleaned dataset saved to: {CLEANED_DATA_PATH}")


if __name__ == "__main__":
    main()
