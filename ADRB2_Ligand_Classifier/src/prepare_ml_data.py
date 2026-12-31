"""
Prepare scaffold-aware train/test datasets for ADRB2 ligand classification.

Inputs:
    data/processed/adrb2_fingerprints.csv
    data/processed/adrb2_compound_level.csv

Outputs:
    data/processed/train.csv
    data/processed/test.csv

What this script does:
1. Reads the Morgan fingerprint dataset with pandas.
2. Matches every compound to its original SMILES from the compound-level
   dataset using molecule_chembl_id.
3. Calculates a Bemis-Murcko scaffold for every compound with RDKit.
4. Groups compounds by scaffold and reports group sizes.
5. Creates a deterministic, scaffold-aware approximately 80/20 split.
   Whole scaffold groups are always placed in either train or test, never split.
6. Checks that both classes (AGONIST and ANTAGONIST) occur in both splits.
7. Saves train.csv and test.csv with IDs, SMILES, labels, scaffolds, and
   all 2048 Morgan fingerprint bits.

Run from the project root with:
    python src/prepare_ml_data.py
"""

import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold


RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINGERPRINTS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "adrb2_fingerprints.csv"
)
COMPOUND_PATH = (
    PROJECT_ROOT / "data" / "processed" / "adrb2_compound_level.csv"
)
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.csv"

RANDOM_SEED = 42
TEST_FRACTION = 0.20
MAX_RESTARTS = 100
MAX_LOCAL_SEARCH_STEPS = 500

ID_COLUMN_CANDIDATES = ["molecule_chembl_id", "1. molecule_chembl_id"]
SMILES_COLUMN_CANDIDATES = ["smiles", "Smiles", "SMILES"]
LABEL_COLUMN_CANDIDATES = ["label", "Action Type", "action_type", "final_label"]
FINGERPRINT_PREFIX = "morgan_bit_"
EXPECTED_FINGERPRINT_BITS = 2048


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def find_column(columns, candidates, description):
    """Find a column by exact name first, then case-insensitive match."""
    for candidate in candidates:
        if candidate in columns:
            return candidate
    lowercase = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        if candidate.strip().lower() in lowercase:
            return lowercase[candidate.strip().lower()]
    raise ValueError(
        f"Could not identify the {description} column. "
        f"Looked for {candidates}; found {list(columns)}."
    )


def clean_string_series(series):
    """Turn a pandas text column into trimmed strings without NaN values."""
    return series.fillna("").astype(str).str.strip()


def load_inputs():
    """Read fingerprint and compound-level datasets and validate columns."""
    for path in (FINGERPRINTS_PATH, COMPOUND_PATH):
        if not path.exists():
            sys.exit(f"Input file not found: {path}")

    fingerprints = pd.read_csv(FINGERPRINTS_PATH, encoding="utf-8-sig")
    compounds = pd.read_csv(COMPOUND_PATH, encoding="utf-8-sig")

    fp_columns = list(fingerprints.columns)
    compound_columns = list(compounds.columns)

    try:
        fp_id_column = find_column(fp_columns, ID_COLUMN_CANDIDATES, "molecule ID")
        fp_smiles_column = find_column(fp_columns, SMILES_COLUMN_CANDIDATES, "SMILES")
        fp_label_column = find_column(fp_columns, LABEL_COLUMN_CANDIDATES, "label")

        compound_id_column = find_column(
            compound_columns, ID_COLUMN_CANDIDATES, "molecule ID"
        )
        compound_smiles_column = find_column(
            compound_columns, SMILES_COLUMN_CANDIDATES, "SMILES"
        )
        compound_label_column = find_column(
            compound_columns, LABEL_COLUMN_CANDIDATES, "label"
        )
    except ValueError as error:
        sys.exit(str(error))

    fingerprint_columns = [
        column for column in fp_columns if str(column).startswith(FINGERPRINT_PREFIX)
    ]
    if len(fingerprint_columns) != EXPECTED_FINGERPRINT_BITS:
        sys.exit(
            "Expected "
            f"{EXPECTED_FINGERPRINT_BITS} columns starting with "
            f"'{FINGERPRINT_PREFIX}', but found {len(fingerprint_columns)}."
        )

    return (
        fingerprints,
        compounds,
        fp_id_column,
        fp_smiles_column,
        fp_label_column,
        fingerprint_columns,
        compound_id_column,
        compound_smiles_column,
        compound_label_column,
    )


def match_original_compounds(
    fingerprints,
    compounds,
    fp_id_column,
    fp_smiles_column,
    fp_label_column,
    compound_id_column,
    compound_smiles_column,
    compound_label_column,
):
    """Match each fingerprint row to original SMILES using molecule_chembl_id."""
    fingerprints = fingerprints.copy()
    compounds = compounds.copy()

    fingerprints[fp_id_column] = clean_string_series(fingerprints[fp_id_column])
    compounds[compound_id_column] = clean_string_series(compounds[compound_id_column])

    if fingerprints[fp_id_column].duplicated().any():
        duplicated_ids = sorted(
            fingerprints.loc[
                fingerprints[fp_id_column].duplicated(keep=False), fp_id_column
            ].unique()
        )
        sys.exit(
            "Fingerprint file contains duplicate molecule IDs: "
            + ", ".join(duplicated_ids[:10])
        )
    if compounds[compound_id_column].duplicated().any():
        duplicated_ids = sorted(
            compounds.loc[
                compounds[compound_id_column].duplicated(keep=False),
                compound_id_column,
            ].unique()
        )
        sys.exit(
            "Compound-level file contains duplicate molecule IDs: "
            + ", ".join(duplicated_ids[:10])
        )

    compounds[compound_smiles_column] = clean_string_series(
        compounds[compound_smiles_column]
    )
    compounds[compound_label_column] = clean_string_series(
        compounds[compound_label_column]
    )
    fingerprints[fp_smiles_column] = clean_string_series(
        fingerprints[fp_smiles_column]
    )
    fingerprints[fp_label_column] = clean_string_series(
        fingerprints[fp_label_column]
    )

    original_smiles_map = dict(
        zip(compounds[compound_id_column], compounds[compound_smiles_column])
    )
    original_label_map = dict(
        zip(compounds[compound_id_column], compounds[compound_label_column])
    )

    fingerprint_ids = set(fingerprints[fp_id_column])
    compound_ids = set(compounds[compound_id_column])
    missing_in_compounds = sorted(fingerprint_ids - compound_ids)
    if missing_in_compounds:
        sys.exit(
            "Some fingerprint compounds were not found in the compound-level "
            "dataset using molecule_chembl_id: "
            + ", ".join(missing_in_compounds[:10])
        )

    extra_in_compounds = sorted(compound_ids - fingerprint_ids)
    if extra_in_compounds:
        print(
            "Note: compound IDs present in the compound-level file but not in "
            f"the fingerprint file: {len(extra_in_compounds)}"
        )

    fingerprints["original_smiles"] = fingerprints[fp_id_column].map(original_smiles_map)
    fingerprints["original_label"] = fingerprints[fp_id_column].map(original_label_map)

    missing_smiles = fingerprints[fingerprints["original_smiles"].isna()]
    if len(missing_smiles):
        sys.exit(
            f"{len(missing_smiles)} fingerprint records have no matched original SMILES."
        )

    smiles_mismatch = fingerprints[
        fingerprints[fp_smiles_column] != fingerprints["original_smiles"]
    ]
    if len(smiles_mismatch):
        print(
            "ERROR: SMILES differs between the fingerprint file and the "
            f"compound-level file for {len(smiles_mismatch)} compounds:"
        )
        for _, row in smiles_mismatch.head(10).iterrows():
            print(f"  {row[fp_id_column]}")
        sys.exit("Stopped because matched SMILES strings are inconsistent.")

    label_mismatch = (
        fingerprints[fp_label_column].str.upper()
        != fingerprints["original_label"].str.upper()
    )
    if label_mismatch.any():
        print(
            "ERROR: Label differs between the fingerprint file and the "
            f"compound-level file for {int(label_mismatch.sum())} compounds:"
        )
        for _, row in fingerprints[label_mismatch].head(10).iterrows():
            print(
                f"  {row[fp_id_column]}: "
                f"fingerprints={row[fp_label_column]!r}, "
                f"compound={row['original_label']!r}"
            )
        sys.exit("Stopped because matched labels are inconsistent.")

    # Use the matched original SMILES and label from the compound-level file.
    fingerprints[fp_smiles_column] = fingerprints["original_smiles"]
    fingerprints[fp_label_column] = fingerprints["original_label"].str.upper()
    fingerprints = fingerprints.drop(columns=["original_smiles", "original_label"])
    fingerprints = fingerprints.reset_index(drop=True)

    print(f"Fingerprint compounds loaded: {len(fingerprints)}")
    print("All fingerprint compounds matched to original SMILES by molecule_chembl_id.")
    return fingerprints, fp_id_column, fp_smiles_column, fp_label_column


def add_scaffolds(fingerprints, fp_id_column, fp_smiles_column):
    """Calculate Bemis-Murcko scaffolds using RDKit."""
    scaffolds = []
    failures = []

    for row_index, row in fingerprints.iterrows():
        compound_id = row[fp_id_column]
        smiles = row[fp_smiles_column]
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            failures.append((compound_id, smiles))
            scaffolds.append(None)
            continue

        scaffold = MurckoScaffold.MurckoScaffoldSmiles(
            mol=molecule,
            includeChirality=False,
        )
        scaffolds.append(scaffold)

    if failures:
        print("ERROR: Could not parse SMILES for scaffold calculation:")
        for compound_id, smiles in failures:
            print(f"  {compound_id}: {smiles}")
        sys.exit("Stopped because some structures could not be processed.")

    fingerprints = fingerprints.copy()
    fingerprints["scaffold"] = scaffolds
    return fingerprints


def split_score(test_groups, targets):
    """Measure how far a test set candidate is from the desired split."""
    total = sum(group["total"] for group in test_groups)
    agonists = sum(group["agonist"] for group in test_groups)
    antagonists = sum(group["antagonist"] for group in test_groups)
    number_of_groups = len(test_groups)

    return (
        (total - targets["total"]) ** 2
        + (agonists - targets["agonist"]) ** 2
        + (antagonists - targets["antagonist"]) ** 2
        + 2 * (number_of_groups - targets["groups"]) ** 2
    )


def find_scaffold_split(scaffold_groups, targets):
    """
    Find a scaffold-group assignment close to 20% for compounds, classes,
    and scaffold groups. Whole groups are moved or swapped, never split.
    """
    rng = random.Random(RANDOM_SEED)
    group_list = [
        {
            "scaffold": scaffold,
            "total": len(records),
            "agonist": sum(1 for record in records if record == "AGONIST"),
            "antagonist": sum(1 for record in records if record == "ANTAGONIST"),
        }
        for scaffold, records in sorted(scaffold_groups.items())
    ]

    best_result = None

    for _attempt in range(MAX_RESTARTS):
        shuffled = group_list[:]
        rng.shuffle(shuffled)
        initial_test_size = min(targets["groups"], len(shuffled))
        test_groups = shuffled[:initial_test_size]
        train_groups = shuffled[initial_test_size:]

        current_score = split_score(test_groups, targets)

        # Local refinement using whole scaffold groups only.
        for _step in range(MAX_LOCAL_SEARCH_STEPS):
            best_move = None
            best_score = current_score

            # Move one group from test to train.
            for index in range(len(test_groups)):
                candidate = test_groups[:index] + test_groups[index + 1 :]
                score = split_score(candidate, targets)
                if score < best_score:
                    best_score = score
                    best_move = ("move_to_train", index, None)

            # Move one group from train to test.
            for index in range(len(train_groups)):
                candidate = test_groups + [train_groups[index]]
                score = split_score(candidate, targets)
                if score < best_score:
                    best_score = score
                    best_move = ("move_to_test", None, index)

            # Swap one test group with one train group.
            for test_index in range(len(test_groups)):
                base = test_groups[:test_index] + test_groups[test_index + 1 :]
                for train_index in range(len(train_groups)):
                    candidate = base + [train_groups[train_index]]
                    score = split_score(candidate, targets)
                    if score < best_score:
                        best_score = score
                        best_move = ("swap", test_index, train_index)

            if best_move is None:
                break

            move_type, test_index, train_index = best_move
            if move_type == "move_to_train":
                train_groups.append(test_groups.pop(test_index))
            elif move_type == "move_to_test":
                test_groups.append(train_groups.pop(train_index))
            else:
                moved_to_train = test_groups.pop(test_index)
                moved_to_test = train_groups.pop(train_index)
                test_groups.append(moved_to_test)
                train_groups.append(moved_to_train)

            current_score = best_score

        if best_result is None or current_score < best_result["score"]:
            best_result = {
                "score": current_score,
                "test_groups": test_groups[:],
                "train_groups": train_groups[:],
            }
        if current_score == 0:
            break

    return best_result


def main():
    (
        fingerprints,
        compounds,
        fp_id_column,
        fp_smiles_column,
        fp_label_column,
        fingerprint_columns,
        compound_id_column,
        compound_smiles_column,
        compound_label_column,
    ) = load_inputs()

    fingerprints, fp_id_column, fp_smiles_column, fp_label_column = (
        match_original_compounds(
            fingerprints,
            compounds,
            fp_id_column,
            fp_smiles_column,
            fp_label_column,
            compound_id_column,
            compound_smiles_column,
            compound_label_column,
        )
    )

    # ------------------------------------------------------------------
    # Calculate scaffolds and report scaffold groups.
    # ------------------------------------------------------------------
    fingerprints = add_scaffolds(fingerprints, fp_id_column, fp_smiles_column)
    scaffold_to_records = defaultdict(list)
    for _, row in fingerprints.iterrows():
        scaffold_to_records[row["scaffold"]].append(row[fp_label_column])

    number_of_scaffolds = len(scaffold_to_records)
    size_counts = Counter(len(records) for records in scaffold_to_records.values())

    print()
    print("BEMIS-MURCKO SCAFFOLD SUMMARY")
    print("-" * 48)
    print(f"Number of unique scaffolds: {number_of_scaffolds}")
    empty_scaffold_count = len(scaffold_to_records.get("", []))
    print(f"Compounds with an empty scaffold: {empty_scaffold_count}")
    print("Scaffold group sizes:")
    print(f"  {'Group size':>10} {'Scaffolds':>10} {'Compounds':>10}")
    for size in sorted(size_counts):
        number_of_groups = size_counts[size]
        print(f"  {size:>10} {number_of_groups:>10} {size * number_of_groups:>10}")
    print(
        f"Largest scaffold group: {max(len(v) for v in scaffold_to_records.values())} compounds"
    )

    # ------------------------------------------------------------------
    # Build a scaffold-aware 80/20 split with a fixed seed.
    # ------------------------------------------------------------------
    total_compounds = len(fingerprints)
    label_counts = Counter(fingerprints[fp_label_column])
    total_agonists = label_counts.get("AGONIST", 0)
    total_antagonists = label_counts.get("ANTAGONIST", 0)

    targets = {
        "total": round(TEST_FRACTION * total_compounds),
        "agonist": round(TEST_FRACTION * total_agonists),
        "antagonist": round(TEST_FRACTION * total_antagonists),
        "groups": round(TEST_FRACTION * number_of_scaffolds),
    }

    print()
    print("SPLIT TARGETS")
    print("-" * 48)
    print(f"Fixed random seed: {RANDOM_SEED}")
    print(
        "Target test size: "
        f"{targets['total']} compounds, {targets['agonist']} agonists, "
        f"{targets['antagonist']} antagonists, {targets['groups']} scaffolds"
    )

    split = find_scaffold_split(scaffold_to_records, targets)
    test_scaffolds = {group["scaffold"] for group in split["test_groups"]}
    train_scaffolds = {group["scaffold"] for group in split["train_groups"]}

    train_mask = fingerprints["scaffold"].isin(train_scaffolds)
    test_mask = fingerprints["scaffold"].isin(test_scaffolds)

    train_df = fingerprints.loc[train_mask].copy()
    test_df = fingerprints.loc[test_mask].copy()

    # Preserve a clear column order: metadata first, then 2048 fingerprint bits.
    output_columns = [fp_id_column, fp_smiles_column, fp_label_column, "scaffold"] + fingerprint_columns
    train_df = train_df[output_columns]
    test_df = test_df[output_columns]

    train_label_counts = Counter(train_df[fp_label_column])
    test_label_counts = Counter(test_df[fp_label_column])

    train_has_both = (
        train_label_counts.get("AGONIST", 0) > 0
        and train_label_counts.get("ANTAGONIST", 0) > 0
    )
    test_has_both = (
        test_label_counts.get("AGONIST", 0) > 0
        and test_label_counts.get("ANTAGONIST", 0) > 0
    )

    # ------------------------------------------------------------------
    # Validate the split before saving. If it is not reliable, explain why
    # instead of silently falling back to a random compound split.
    # ------------------------------------------------------------------
    test_fraction = len(test_df) / total_compounds if total_compounds else 0.0
    split_errors = []

    if len(train_df) + len(test_df) != total_compounds:
        split_errors.append("not every compound was assigned to exactly one split")
    if train_mask.any() and test_mask.any() and (train_mask & test_mask).any():
        split_errors.append("some compounds were assigned to both splits")
    if train_scaffolds & test_scaffolds:
        split_errors.append("some scaffolds occur in both train and test")
    if not (0.15 <= test_fraction <= 0.25):
        split_errors.append(
            f"test fraction is {test_fraction:.1%}, outside the 15%-25% range"
        )
    if not train_has_both:
        split_errors.append("train does not contain both agonists and antagonists")
    if not test_has_both:
        split_errors.append("test does not contain both agonists and antagonists")

    print()
    print("SCAFFOLD-AWARE TRAIN/TEST SPLIT")
    print("-" * 48)
    print(
        f"Train: {len(train_df)} compounds ({len(train_df) / total_compounds:.1%}), "
        f"{len(train_scaffolds)} scaffolds"
    )
    print(
        f"  Agonists: {train_label_counts.get('AGONIST', 0)}, "
        f"Antagonists: {train_label_counts.get('ANTAGONIST', 0)}"
    )
    print(
        f"Test : {len(test_df)} compounds ({len(test_df) / total_compounds:.1%}), "
        f"{len(test_scaffolds)} scaffolds"
    )
    print(
        f"  Agonists: {test_label_counts.get('AGONIST', 0)}, "
        f"Antagonists: {test_label_counts.get('ANTAGONIST', 0)}"
    )
    print(f"Both classes in train: {'YES' if train_has_both else 'NO'}")
    print(f"Both classes in test : {'YES' if test_has_both else 'NO'}")
    print(
        "Scaffold overlap between train and test: "
        f"{len(train_scaffolds & test_scaffolds)}"
    )
    print(f"Split optimization score (lower is better): {split['score']}")

    if split_errors:
        print()
        print("ERROR: A reliable scaffold-aware split could not be created:")
        for error in split_errors:
            print(f"  - {error}")
        sys.exit(
            "Stopped without writing train.csv/test.csv and without falling "
            "back to a random compound split."
        )

    # ------------------------------------------------------------------
    # Save train and test datasets.
    # ------------------------------------------------------------------
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print()
    print(f"Saved training dataset to: {TRAIN_PATH}")
    print(f"Saved testing dataset to : {TEST_PATH}")
    print(f"Columns in each split: {len(output_columns)}")
    print(
        f"Feature columns: {len(fingerprint_columns)} Morgan fingerprint bits"
    )


if __name__ == "__main__":
    main()
