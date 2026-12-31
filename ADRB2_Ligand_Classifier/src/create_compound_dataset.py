"""
Create a one-row-per-compound dataset from the cleaned ADRB2 records.

Input (assay-level records, read only):
    data/processed/adrb2_cleaned.csv

Output (one row per unique compound):
    data/processed/adrb2_compound_level.csv

What this script does:
1. Groups cleaned assay-level records by molecule ChEMBL ID.
2. Checks that each compound has exactly one AGONIST or ANTAGONIST label.
3. Checks whether one compound ID has multiple different SMILES strings.
4. Checks whether the same SMILES appears under multiple compound IDs.
5. Excludes any compound with inconsistent labels or inconsistent structures,
   and prints the affected IDs instead of choosing a value silently.
6. Writes molecule_chembl_id, smiles, and label for each valid compound.
7. Leaves the original cleaned assay-level dataset unchanged.

Run from the project root with:
    python src/create_compound_dataset.py
"""

import csv
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# File paths and settings
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "adrb2_cleaned.csv"
COMPOUND_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "adrb2_compound_level.csv"

# The cleaned file keeps the original raw header with its "1. " prefix.
MOLECULE_ID_COLUMN_CANDIDATES = (
    "1. molecule_chembl_id",
    "molecule_chembl_id",
)

REQUIRED_COLUMNS = ["Action Type", "Smiles"]
ALLOWED_LABELS = {"AGONIST", "ANTAGONIST"}
OUTPUT_COLUMNS = ["molecule_chembl_id", "smiles", "label"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def clean_text(value):
    """Return a trimmed string and turn None into an empty string."""
    return (value or "").strip()


def find_molecule_id_column(columns):
    """Find the molecule ID column in either the raw or cleaned name format."""
    for candidate in MOLECULE_ID_COLUMN_CANDIDATES:
        if candidate in columns:
            return candidate
    raise ValueError(
        "Could not find a molecule ChEMBL ID column. Expected one of: "
        + ", ".join(MOLECULE_ID_COLUMN_CANDIDATES)
    )


def read_cleaned_records(csv_path):
    """Read the cleaned assay-level CSV without modifying it."""
    if not csv_path.exists():
        sys.exit(f"Input file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            sys.exit(f"The CSV file has no header row: {csv_path}")
        columns = list(reader.fieldnames)
        rows = list(reader)

    malformed_rows = [index + 2 for index, row in enumerate(rows) if None in row]
    if malformed_rows:
        preview = ", ".join(str(line) for line in malformed_rows[:5])
        sys.exit(
            f"Found {len(malformed_rows)} malformed row(s) with extra fields "
            f"(CSV line numbers: {preview})."
        )

    missing_columns = []
    if not any(candidate in columns for candidate in MOLECULE_ID_COLUMN_CANDIDATES):
        missing_columns.append("molecule ChEMBL ID column")
    missing_columns.extend(
        column for column in REQUIRED_COLUMNS if column not in columns
    )
    if missing_columns:
        sys.exit("Missing required column(s): " + ", ".join(missing_columns))

    return columns, rows


def print_wrapped_items(title, items, width=88):
    """Print a count and wrapped comma-separated list."""
    if not items:
        print(f"{title}: none")
        return
    print(f"{title}: {len(items)}")
    for line in textwrap.wrap(", ".join(items), width=width):
        print("  " + line)


def main():
    columns, rows = read_cleaned_records(CLEANED_DATA_PATH)
    molecule_id_column = find_molecule_id_column(columns)

    # ------------------------------------------------------------------
    # Step 1: Group assay-level records by molecule ChEMBL ID.
    # ------------------------------------------------------------------
    records_by_compound = defaultdict(list)
    blank_id_records = 0

    for row in rows:
        molecule_id = clean_text(row.get(molecule_id_column))
        if not molecule_id:
            blank_id_records += 1
            continue
        records_by_compound[molecule_id].append(row)

    print(f"Input cleaned assay-level records: {len(rows)}")
    print(f"Unique molecule ChEMBL IDs found: {len(records_by_compound)}")
    if blank_id_records:
        print(f"Records skipped because the molecule ChEMBL ID was blank: {blank_id_records}")

    # These dictionaries hold details for every compound group.
    labels_by_compound = {}
    smiles_by_compound = {}
    label_inconsistencies = {}
    structure_inconsistencies = {}

    # ------------------------------------------------------------------
    # Steps 2 and 3: Check labels and SMILES within each compound ID.
    # ------------------------------------------------------------------
    for molecule_id, compound_records in records_by_compound.items():
        labels = sorted(
            {
                clean_text(record.get("Action Type")).upper()
                for record in compound_records
            }
        )
        smiles_values = sorted(
            {
                clean_text(record.get("Smiles"))
                for record in compound_records
            }
        )

        labels_by_compound[molecule_id] = labels
        smiles_by_compound[molecule_id] = smiles_values

        labels_ok = (
            len(labels) == 1
            and labels[0] in ALLOWED_LABELS
        )
        smiles_ok = (
            len(smiles_values) == 1
            and smiles_values[0] != ""
        )

        if not labels_ok:
            label_inconsistencies[molecule_id] = labels
        if not smiles_ok:
            structure_inconsistencies[molecule_id] = smiles_values

    print()
    print("WITHIN-COMPOUND CONSISTENCY CHECKS")
    print("-" * 48)
    print(
        "Compounds with more than one label (or a missing/invalid label): "
        f"{len(label_inconsistencies)}"
    )
    for molecule_id in sorted(label_inconsistencies):
        labels = label_inconsistencies[molecule_id]
        shown = labels if labels else ["(blank)"]
        print(f"  {molecule_id}: labels={shown}")

    multiple_smiles_ids = [
        molecule_id
        for molecule_id, smiles_values in smiles_by_compound.items()
        if len(smiles_values) > 1
    ]
    print(
        "Compounds with different SMILES strings across their records: "
        f"{len(multiple_smiles_ids)}"
    )
    for molecule_id in sorted(multiple_smiles_ids):
        smiles_values = smiles_by_compound[molecule_id]
        print(
            f"  {molecule_id}: {len(smiles_values)} distinct SMILES "
            f"across {len(records_by_compound[molecule_id])} records"
        )
        for smiles in smiles_values:
            print(f"    - {smiles}")

    inconsistent_compounds = (
        set(label_inconsistencies) | set(structure_inconsistencies)
    )
    print(
        "Compounds excluded due to inconsistent structures or labels: "
        f"{len(inconsistent_compounds)}"
    )

    # ------------------------------------------------------------------
    # Step 4: Find identical SMILES shared by different compound IDs.
    # This is reported but not silently removed, because the compound IDs
    # remain distinct identifiers. The dataset keeps them unless they also
    # fail the label/structure consistency check above.
    # ------------------------------------------------------------------
    ids_by_smiles = defaultdict(set)
    for molecule_id, smiles_values in smiles_by_compound.items():
        for smiles in smiles_values:
            if smiles:
                ids_by_smiles[smiles].add(molecule_id)

    duplicate_structure_groups = {
        smiles: sorted(molecule_ids)
        for smiles, molecule_ids in ids_by_smiles.items()
        if len(molecule_ids) > 1
    }
    duplicate_structure_compound_ids = {
        molecule_id
        for molecule_ids in duplicate_structure_groups.values()
        for molecule_id in molecule_ids
    }

    print()
    print("DUPLICATE STRUCTURE CHECK ACROSS COMPOUND IDs")
    print("-" * 48)
    print(
        "Duplicate structures across different compound IDs: "
        f"{len(duplicate_structure_groups)} structure group(s), "
        f"involving {len(duplicate_structure_compound_ids)} compound ID(s)"
    )
    for smiles, molecule_ids in sorted(duplicate_structure_groups.items()):
        print(f"  Structure shared by {len(molecule_ids)} compound IDs:")
        print(f"    SMILES: {smiles}")
        print(f"    IDs   : {', '.join(molecule_ids)}")

    # ------------------------------------------------------------------
    # Step 5: Build one row per valid, unique compound.
    # ------------------------------------------------------------------
    compound_rows = []
    for molecule_id in sorted(records_by_compound):
        if molecule_id in inconsistent_compounds:
            continue

        labels = labels_by_compound[molecule_id]
        smiles_values = smiles_by_compound[molecule_id]

        # We already checked that both lists contain exactly one valid value.
        compound_rows.append(
            {
                "molecule_chembl_id": molecule_id,
                "smiles": smiles_values[0],
                "label": labels[0],
            }
        )

    # ------------------------------------------------------------------
    # Step 6: Save the compound-level dataset. The cleaned assay-level file
    # is never opened for writing, so it and its provenance are preserved.
    # ------------------------------------------------------------------
    COMPOUND_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with COMPOUND_DATA_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(compound_rows)

    label_counts = Counter(row["label"] for row in compound_rows)

    print()
    print("=" * 52)
    print("COMPOUND-LEVEL DATASET SUMMARY")
    print("=" * 52)
    print(f"Total unique compounds: {len(records_by_compound)}")
    print(f"Unique compounds written to output: {len(compound_rows)}")
    print(f"Number of unique agonists: {label_counts['AGONIST']}")
    print(f"Number of unique antagonists: {label_counts['ANTAGONIST']}")
    print(
        "Number of compounds excluded due to inconsistent structures or labels: "
        f"{len(inconsistent_compounds)}"
    )
    print(
        "Number of duplicate structures across different compound IDs: "
        f"{len(duplicate_structure_groups)}"
    )
    print(f"Compound-level dataset saved to: {COMPOUND_DATA_PATH}")
    print(
        "Assay-level cleaned dataset preserved unchanged: "
        f"{CLEANED_DATA_PATH}"
    )


if __name__ == "__main__":
    main()
