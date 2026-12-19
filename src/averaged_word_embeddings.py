
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# 1. Project paths
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "dataset" / "final"

GLOVE_PATH = (
    ROOT / "embeddings" / "glove.twitter.27B.100d.txt"
)

RESULTS_DIR = ROOT / "results" / "averaged_embeddings"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDING_DIM = 100

# 2. Load cleaned datasets
datasets = {
    "train": pd.read_csv(DATA_DIR / "train_final.csv"),
    "validation": pd.read_csv(DATA_DIR / "validation_final.csv"),
    "test": pd.read_csv(DATA_DIR / "test_final.csv")
}

expected_sizes = {
    "train": 15923,
    "validation": 1988,
    "test": 1986
}

for name, df in datasets.items():

    if len(df) != expected_sizes[name]:
        raise ValueError(f"Unexpected dataset size: {name}")

    if df["text"].isna().any():
        raise ValueError(f"Missing text in {name}")

# 3. Tokenisation
def tokenize(text):
    return re.findall(r"(?u)\b\w+\b", text.lower())


tokenized = {}

for name, df in datasets.items():

    tokenized[name] = [
        tokenize(text) for text in df["text"]
    ]

# 4. Collect words required for extraction
required_words = set()

for documents in tokenized.values():

    for tokens in documents:
        required_words.update(tokens)

print("\n===== VOCABULARY =====")
print("Required unique words:", len(required_words))

# 5. Load required GloVe vectors only
embeddings = {}

print("\nLoading GloVe vectors...")

with open(GLOVE_PATH, encoding="utf-8") as file:

    for line in file:

        # Preserve special Unicode tokens
        word, separator, values = (
            line.rstrip("\r\n").partition(" ")
        )

        if word not in required_words:
            continue

        vector = np.fromstring(
            values,
            sep=" ",
            dtype=np.float32
        )

        if vector.shape != (EMBEDDING_DIM,):
            continue

        if not np.isfinite(vector).all():
            continue

        embeddings[word] = vector

print("Matched GloVe words:", len(embeddings))

# 6. Average word embeddings
def average_embedding(tokens):

    vectors = [
        embeddings[word]
        for word in tokens
        if word in embeddings
    ]

    if not vectors:
        return np.zeros(
            EMBEDDING_DIM,
            dtype=np.float32
        )

    return np.mean(
        vectors,
        axis=0,
        dtype=np.float32
    )

# 7. Extract features and analyse coverage
coverage_results = []

for name, documents in tokenized.items():

    print(f"\n===== {name.upper()} =====")

    unique_words = {
        word
        for tokens in documents
        for word in tokens
    }

    matched_unique = (
        unique_words & embeddings.keys()
    )

    oov_words = (
        unique_words - embeddings.keys()
    )

    total_tokens = sum(
        len(tokens) for tokens in documents
    )

    matched_tokens = sum(
        word in embeddings
        for tokens in documents
        for word in tokens
    )

    no_match_tweets = sum(
        not any(word in embeddings for word in tokens)
        for tokens in documents
    )

    unique_coverage = (
        len(matched_unique) / len(unique_words) * 100
        if unique_words else 0
    )

    token_coverage = (
        matched_tokens / total_tokens * 100
        if total_tokens else 0
    )

    X = np.stack([
        average_embedding(tokens)
        for tokens in documents
    ])

    y = datasets[name]["label"].to_numpy(
        dtype=np.int64
    )

    assert X.shape == (
        len(documents),
        EMBEDDING_DIM
    )

    assert np.isfinite(X).all()

    print("Samples:", len(documents))
    print("Unique words:", len(unique_words))
    print("Matched unique words:", len(matched_unique))
    print("OOV unique words:", len(oov_words))

    print(f"Unique word coverage: {unique_coverage:.4f}%")
    print(f"Token coverage: {token_coverage:.4f}%")

    print("Tweets without matched words:", no_match_tweets)
    print("Feature matrix shape:", X.shape)

    # Save numerical features
    np.savez_compressed(
        RESULTS_DIR / f"{name}_embeddings.npz",
        X=X,
        y=y
    )

    # Save OOV words for review
    pd.DataFrame({
        "word": sorted(oov_words)
    }).to_csv(
        RESULTS_DIR / f"{name}_oov_words.csv",
        index=False
    )

    coverage_results.append({
        "split": name,
        "samples": len(documents),
        "unique_words": len(unique_words),
        "matched_unique_words": len(matched_unique),
        "oov_unique_words": len(oov_words),
        "unique_coverage_pct": unique_coverage,
        "total_tokens": total_tokens,
        "matched_tokens": matched_tokens,
        "token_coverage_pct": token_coverage,
        "no_match_tweets": no_match_tweets,
        "embedding_dimensions": EMBEDDING_DIM
    })

# 8. Save coverage statistics
coverage = pd.DataFrame(coverage_results)

coverage.to_csv(
    RESULTS_DIR / "embedding_coverage.csv",
    index=False
)

# 9. Coverage comparison plot
ax = coverage.set_index("split")[
    ["unique_coverage_pct", "token_coverage_pct"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "seagreen"]
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%")

plt.title("GloVe Vocabulary and Token Coverage")
plt.xlabel("Dataset Split")
plt.ylabel("Coverage (%)")
plt.ylim(0, 110)
plt.xticks(rotation=0)
plt.legend(["Unique Word Coverage", "Token Coverage"])
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "embedding_coverage.png",
    dpi=300
)

plt.close()

# 10. Save OOV distribution plot
fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    coverage["split"],
    coverage["oov_unique_words"],
    color="darkorange"
)

ax.bar_label(bars)

ax.set_title("Out-of-Vocabulary Words by Dataset Split")
ax.set_xlabel("Dataset Split")
ax.set_ylabel("Unique OOV Words")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "oov_distribution.png",
    dpi=300
)

plt.close()

print("\n===== FEATURE EXTRACTION COMPLETED =====")
print("Results saved in:", RESULTS_DIR)
