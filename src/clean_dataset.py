
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR = BASE_DIR / "dataset" / "final"
RESULTS_DIR = BASE_DIR / "results" / "cleaning"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

splits = ["train", "validation", "test"]

datasets = {}
statistics = {}
removed_records = []


# =====================================
# 1. Load preprocessed datasets
# =====================================

for split in splits:

    df = pd.read_csv(
        INPUT_DIR / f"{split}_processed.csv",
        keep_default_na=False
    )

    df["source_split"] = split
    df["source_row"] = range(len(df))

    datasets[split] = df

    statistics[split] = {
        "split": split,
        "original_samples": len(df),
        "empty_removed": 0,
        "conflicts_removed": 0,
        "duplicates_removed": 0,
        "leakage_removed": 0
    }


# =====================================
# 2. Remove empty texts
# =====================================

for split in splits:

    df = datasets[split]

    empty_mask = (
        df["clean_text"].str.strip() == ""
    )

    removed = df[empty_mask].copy()
    removed["removal_reason"] = "empty_text"

    removed_records.append(removed)

    statistics[split]["empty_removed"] = len(removed)

    datasets[split] = df[~empty_mask].copy()


# =====================================
# 3. Identify conflicting labels
# =====================================

all_data = pd.concat(
    datasets.values(),
    ignore_index=True
)

label_counts = all_data.groupby(
    "clean_text"
)["label"].nunique()

conflicting_texts = set(
    label_counts[label_counts > 1].index
)

print(
    "Conflicting unique texts:",
    len(conflicting_texts)
)


# =====================================
# 4. Quarantine conflicting samples
# =====================================

for split in splits:

    df = datasets[split]

    conflict_mask = df["clean_text"].isin(
        conflicting_texts
    )

    removed = df[conflict_mask].copy()
    removed["removal_reason"] = "conflicting_label"

    removed_records.append(removed)

    statistics[split]["conflicts_removed"] = len(
        removed
    )

    datasets[split] = df[~conflict_mask].copy()


# =====================================
# 5. Remove within-split duplicates
# =====================================

for split in splits:

    df = datasets[split]

    duplicate_mask = df["clean_text"].duplicated(
        keep="first"
    )

    removed = df[duplicate_mask].copy()
    removed["removal_reason"] = "duplicate_text"

    removed_records.append(removed)

    statistics[split]["duplicates_removed"] = len(
        removed
    )

    datasets[split] = df[~duplicate_mask].copy()


# =====================================
# 6. Remove cross-split leakage
# Priority: Test > Validation > Train
# =====================================

seen_texts = set()

for split in ["test", "validation", "train"]:

    df = datasets[split]

    leakage_mask = df["clean_text"].isin(
        seen_texts
    )

    removed = df[leakage_mask].copy()
    removed["removal_reason"] = "cross_split_leakage"

    removed_records.append(removed)

    statistics[split]["leakage_removed"] = len(
        removed
    )

    datasets[split] = df[~leakage_mask].copy()

    seen_texts.update(
        datasets[split]["clean_text"]
    )


# =====================================
# 7. Verify final datasets
# =====================================

print("\nFINAL DATA QUALITY CHECK")

for split in splits:

    df = datasets[split]

    duplicates = df["clean_text"].duplicated().sum()

    empty = (
        df["clean_text"].str.strip() == ""
    ).sum()

    print(f"\n{split}:")
    print("Samples:", len(df))
    print("Duplicates:", duplicates)
    print("Empty texts:", empty)

    assert duplicates == 0
    assert empty == 0


pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]

print("\nFINAL LEAKAGE CHECK")

for split_a, split_b in pairs:

    overlap = (
        set(datasets[split_a]["clean_text"])
        & set(datasets[split_b]["clean_text"])
    )

    print(
        f"{split_a} vs {split_b}: "
        f"{len(overlap)} shared texts"
    )

    assert len(overlap) == 0


final_data = pd.concat(
    datasets.values(),
    ignore_index=True
)

final_conflicts = (
    final_data.groupby("clean_text")["label"]
    .nunique()
    .gt(1)
    .sum()
)

print(
    "\nRemaining conflicting texts:",
    final_conflicts
)

assert final_conflicts == 0


# =====================================
# 8. Save final datasets
# =====================================

for split in splits:

    df = datasets[split]

    statistics[split]["final_samples"] = len(df)

    statistics[split]["total_removed"] = (
        statistics[split]["original_samples"]
        - len(df)
    )

    df.to_csv(
        OUTPUT_DIR / f"{split}_final.csv",
        index=False,
        encoding="utf-8-sig"
    )


# =====================================
# 9. Save cleaning reports
# =====================================

summary = pd.DataFrame(
    statistics.values()
)

summary.to_csv(
    RESULTS_DIR / "cleaning_summary.csv",
    index=False
)

quarantine = pd.concat(
    removed_records,
    ignore_index=True
)

quarantine.to_csv(
    RESULTS_DIR / "quarantined_samples.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nCLEANING SUMMARY")
print(summary.to_string(index=False))

print("\nTotal original samples: 20000")
print("Total final samples:", len(final_data))
print("Total removed samples:", len(quarantine))


# =====================================
# 10. Final class distribution
# =====================================

class_distribution = pd.crosstab(
    final_data["label"],
    final_data["source_split"]
)

class_distribution.to_csv(
    RESULTS_DIR / "final_class_distribution.csv"
)

print("\nFINAL CLASS DISTRIBUTION")
print(class_distribution)

print("\nDataset cleaning completed successfully.")
