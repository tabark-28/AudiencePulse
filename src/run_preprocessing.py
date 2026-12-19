
from pathlib import Path
import json
import pandas as pd

from text_preprocessing import (
    preprocess_text,
    tokenize_text
)


# =====================================
# Project paths
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "dataset" / "cleaned"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
RESULTS_DIR = BASE_DIR / "results" / "preprocessing"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# Load and preprocess datasets
# =====================================

splits = ["train", "validation", "test"]

processed_data = {}
statistics = []

for split in splits:

    print(f"\nProcessing {split} dataset...")

    file_path = INPUT_DIR / f"{split}.csv"

    df = pd.read_csv(file_path)

    # Validate required columns
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(
            f"{split}: text and label columns are required."
        )

    # Check missing values
    if df[["text", "label"]].isna().any().any():
        raise ValueError(
            f"{split}: Missing values detected."
        )

    original_count = len(df)

    # Preserve original text
    df["clean_text"] = df["text"].apply(
        preprocess_text
    )

    # Tokenisation
    df["tokens"] = df["clean_text"].apply(
        tokenize_text
    )

    # Calculate text lengths
    df["original_length"] = df["text"].str.len()
    df["clean_length"] = df["clean_text"].str.len()
    df["token_count"] = df["tokens"].apply(len)

    # Quality checks
    empty_count = (df["clean_text"] == "").sum()

    duplicate_count = df["clean_text"].duplicated().sum()

    changed_count = (
        df["text"] != df["clean_text"]
    ).sum()

    statistics.append({
        "split": split,
        "original_samples": original_count,
        "processed_samples": len(df),
        "modified_texts": changed_count,
        "empty_texts": empty_count,
        "duplicate_texts": duplicate_count,
        "mean_original_length":
            df["original_length"].mean(),
        "mean_clean_length":
            df["clean_length"].mean(),
        "mean_token_count":
            df["token_count"].mean()
    })

    processed_data[split] = df.copy()

    # Save tokens as JSON strings in CSV
    df["tokens"] = df["tokens"].apply(
        lambda tokens: json.dumps(
            tokens,
            ensure_ascii=False
        )
    )

    output_file = (
        OUTPUT_DIR / f"{split}_processed.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Original samples: {original_count}")
    print(f"Processed samples: {len(df)}")
    print(f"Modified texts: {changed_count}")
    print(f"Empty texts: {empty_count}")
    print(f"Duplicates: {duplicate_count}")

    print("\nExamples:")
    print(
        df[
            ["text", "clean_text", "tokens", "label"]
        ].head(3).to_string(index=False)
    )


# =====================================
# Save preprocessing statistics
# =====================================

summary = pd.DataFrame(statistics)

summary.to_csv(
    RESULTS_DIR / "preprocessing_statistics.csv",
    index=False
)

print("\nPREPROCESSING SUMMARY")
print(summary.to_string(index=False))


# =====================================
# Check cross-split leakage
# =====================================

pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]

leakage_records = []

print("\nCROSS-SPLIT LEAKAGE CHECK")

for split_a, split_b in pairs:

    texts_a = set(
        processed_data[split_a]["clean_text"]
    )

    texts_b = set(
        processed_data[split_b]["clean_text"]
    )

    shared = texts_a.intersection(texts_b)
    shared.discard("")

    print(
        f"{split_a} vs {split_b}: "
        f"{len(shared)} shared unique texts"
    )

    for text in sorted(shared):

        leakage_records.append({
            "split_a": split_a,
            "split_b": split_b,
            "shared_text": text
        })


leakage_df = pd.DataFrame(
    leakage_records,
    columns=["split_a", "split_b", "shared_text"]
)

leakage_df.to_csv(
    RESULTS_DIR / "post_preprocessing_leakage.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# Check conflicting labels
# =====================================

all_data = pd.concat(
    processed_data.values(),
    ignore_index=True
)

label_counts = all_data.groupby(
    "clean_text"
)["label"].nunique()

conflicting_texts = set(
    label_counts[label_counts > 1].index
)

conflicts = all_data[
    all_data["clean_text"].isin(conflicting_texts)
]

conflicts[
    ["text", "clean_text", "label"]
].to_csv(
    RESULTS_DIR / "post_preprocessing_conflicts.csv",
    index=False,
    encoding="utf-8-sig"
)

print(
    f"\nConflicting unique texts: "
    f"{len(conflicting_texts)}"
)

print("\nPreprocessing completed successfully.")
