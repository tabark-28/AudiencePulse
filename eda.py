
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Load datasets
train = pd.read_csv("dataset/train.csv")
valid = pd.read_csv("dataset/validation.csv")
test = pd.read_csv("dataset/test.csv")

datasets = {
    "Train": train,
    "Validation": valid,
    "Test": test
}

all_data = pd.concat(datasets, names=["split"]).reset_index(
    level=0
).reset_index(drop=True)

emotion_map = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

all_data["emotion"] = all_data["label"].map(emotion_map)

Path("eda_results").mkdir(exist_ok=True)

# 2. Dataset size
print("\n===== DATASET SIZE =====")

for name, df in datasets.items():
    print(f"{name}: {len(df)}")

print(f"Total samples: {len(all_data)}")

# 3. Number of classes
print("\n===== NUMBER OF CLASSES =====")

print("Number of classes:", all_data["label"].nunique())
print("Classes:", all_data["label"].dropna().unique())

# 4. Class distribution
print("\n===== CLASS DISTRIBUTION =====")

distribution = pd.crosstab(
    all_data["emotion"],
    all_data["split"]
).reindex(
    index=list(emotion_map.values()),
    columns=list(datasets),
    fill_value=0
)

distribution["Total"] = distribution.sum(axis=1)

distribution["Percentage"] = (
    distribution["Total"] / len(all_data) * 100
).round(2)

print(distribution)

distribution.to_csv(
    "eda_results/class_distribution.csv"
)

# 5. Missing and empty values
print("\n===== MISSING VALUES =====")

for name, df in datasets.items():
    missing_text = df["text"].isna().sum()

    empty_text = (
        df["text"].fillna("").astype(str).str.strip().eq("")
    ).sum()

    missing_label = df["label"].isna().sum()

    invalid_label = (
        ~df["label"].isin(emotion_map.keys())
        & df["label"].notna()
    ).sum()

    print(f"\n{name}:")
    print("Missing texts:", missing_text)
    print("Empty or missing texts:", empty_text)
    print("Missing labels:", missing_label)
    print("Invalid labels:", invalid_label)

# 6. Text normalization for auditing only
def normalize_text(text):
    return " ".join(str(text).casefold().split())

clean_sets = {}

print("\n===== DUPLICATE TEXTS =====")

for name, df in datasets.items():

    texts = df["text"].dropna().astype(str)
    texts = texts[texts.str.strip().ne("")]

    normalized = texts.apply(normalize_text)

    print(f"\n{name}:")
    print("Exact duplicates:", texts.duplicated().sum())
    print("Normalized duplicates:",
          normalized.duplicated().sum())

    clean_sets[name] = set(normalized)

# 7. Data leakage between splits
print("\n===== DATA LEAKAGE =====")

pairs = [
    ("Train", "Validation"),
    ("Train", "Test"),
    ("Validation", "Test")
]

leakage_records = []

for first, second in pairs:

    overlap = clean_sets[first] & clean_sets[second]

    percentage = (
        len(overlap) / len(clean_sets[second]) * 100
        if clean_sets[second] else 0
    )

    print(f"\n{first} vs {second}")
    print("Shared unique texts:", len(overlap))
    print(f"Unique text overlap: {percentage:.2f}%")

    for text in sorted(overlap):
        leakage_records.append({
            "comparison": f"{first} vs {second}",
            "normalized_text": text
        })

pd.DataFrame(
    leakage_records,
    columns=["comparison", "normalized_text"]
).to_csv(
    "eda_results/data_leakage.csv",
    index=False
)

# 8. Conflicting labels
print("\n===== CONFLICTING LABELS =====")

audit = all_data.dropna(subset=["text", "label"]).copy()

audit["normalized_text"] = audit["text"].apply(
    normalize_text
)

audit = audit[audit["normalized_text"].ne("")]

conflicting = audit.groupby(
    "normalized_text"
)["label"].nunique()

conflicting = conflicting[conflicting > 1]

print("Unique texts with conflicting labels:", len(conflicting))

audit[
    audit["normalized_text"].isin(conflicting.index)
].to_csv(
    "eda_results/conflicting_labels.csv",
    index=False
)

# 9. Text length analysis
print("\n===== TEXT LENGTH ANALYSIS =====")

length_data = all_data.dropna(subset=["text"]).copy()

length_data = length_data[
    length_data["text"].str.strip().ne("")
]

length_data["word_count"] = (
    length_data["text"].str.split().str.len()
)

length_data["char_count"] = (
    length_data["text"].str.len()
)

summary = length_data.groupby("split")[
    ["word_count", "char_count"]
].agg(["min", "mean", "median", "max"])

print(summary.round(2))

print("\nOverall average words:",
      round(length_data["word_count"].mean(), 2))

print("Overall maximum words:",
      length_data["word_count"].max())

print("Overall average characters:",
      round(length_data["char_count"].mean(), 2))

print("Overall maximum characters:",
      length_data["char_count"].max())

summary.to_csv("eda_results/text_length_statistics.csv")

# 10. Class imbalance
print("\n===== CLASS IMBALANCE =====")

counts = all_data["emotion"].value_counts()

print("Largest class:", counts.idxmax(), counts.max())
print("Smallest class:", counts.idxmin(), counts.min())

print("Overall imbalance ratio:",
      round(counts.max() / counts.min(), 2))

train_counts = distribution["Train"]

if train_counts.min() > 0:
    print("Training imbalance ratio:",
          round(train_counts.max() / train_counts.min(), 2))

# 11. Overall class distribution plot
sns.set_theme(style="whitegrid")

plt.figure(figsize=(10, 6))

ax = sns.countplot(
    data=all_data,
    x="emotion",
    order=list(emotion_map.values()),
    color="steelblue"
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Overall Emotion Class Distribution")
plt.xlabel("Emotion")
plt.ylabel("Number of Tweets")
plt.tight_layout()

plt.savefig(
    "eda_results/class_distribution.png",
    dpi=300
)

plt.close()

# 12. Distribution across splits
plt.figure(figsize=(12, 6))

sns.countplot(
    data=all_data,
    x="emotion",
    hue="split",
    hue_order=["Train", "Validation", "Test"],
    order=list(emotion_map.values())
)

plt.title("Class Distribution Across Dataset Splits")
plt.xlabel("Emotion")
plt.ylabel("Number of Tweets")
plt.tight_layout()

plt.savefig(
    "eda_results/split_distribution.png",
    dpi=300
)

plt.close()

# 13. Text length distribution
plt.figure(figsize=(10, 6))

sns.histplot(
    data=length_data,
    x="word_count",
    bins=40,
    color="steelblue"
)

plt.title("Text Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "eda_results/text_length_distribution.png",
    dpi=300
)

plt.close()

print("\nEDA completed successfully!")
print("Results saved in eda_results folder.")
