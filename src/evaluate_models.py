
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import joblib
import torch
import torch.nn as nn

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Project paths
ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results" / "final_evaluation"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TEST_PATH = (
    ROOT / "dataset" / "final" / "test_final.csv"
)

BOW_PATH = (
    ROOT / "results" / "bow_lr"
    / "bow_logistic_regression.joblib"
)

MLP_PATH = (
    ROOT / "results" / "glove_mlp"
    / "best_mlp.pt"
)

EMBEDDING_PATH = (
    ROOT / "results" / "averaged_embeddings"
    / "test_embeddings.npz"
)

emotion_names = [
    "Sadness",
    "Joy",
    "Love",
    "Anger",
    "Fear",
    "Surprise"
]

labels = [0, 1, 2, 3, 4, 5]

# 2. Load the common test dataset
test = pd.read_csv(TEST_PATH)

assert len(test) == 1986
assert test["text"].notna().all()
assert test["label"].isin(labels).all()

y_test = test["label"].to_numpy(dtype=np.int64)

print("===== TEST DATASET =====")
print("Test samples:", len(test))
print("Number of classes:", len(np.unique(y_test)))

# 3. Evaluate Model 1: BoW + Logistic Regression
print("\nLoading Bag of Words + Logistic Regression...")

bow_model = joblib.load(BOW_PATH)

vocabulary_size = len(
    bow_model.named_steps["vectorizer"].vocabulary_
)

assert vocabulary_size == 15188, (
    "Unexpected vocabulary size. "
    "Check that the cleaned baseline model is loaded."
)

X_test_bow = (
    test["text"]
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

bow_predictions = bow_model.predict(X_test_bow)

# 4. Load GloVe test features
with np.load(
    EMBEDDING_PATH,
    allow_pickle=False
) as data:

    X_test_glove = data["X"].astype(np.float32)

    y_test_glove = data["y"].astype(np.int64)


assert X_test_glove.shape == (1986, 100)

assert np.isfinite(X_test_glove).all()

assert np.array_equal(y_test, y_test_glove), (
    "Test label order mismatch!"
)

# 5. Recreate the trained MLP architecture
class EmotionMLP(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(100, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 6)
        )

    def forward(self, x):
        return self.network(x)


# 6. Load the best MLP checkpoint
print("\nLoading Averaged GloVe + MLP...")

mlp_model = EmotionMLP()

mlp_model.load_state_dict(
    torch.load(
        MLP_PATH,
        map_location="cpu",
        weights_only=True
    )
)

mlp_model.eval()

# 7. MLP predictions
with torch.no_grad():

    logits = mlp_model(
        torch.from_numpy(X_test_glove)
    )

    mlp_predictions = (
        logits.argmax(dim=1).numpy()
    )

# 8. Unified evaluation function
def evaluate_model(name, predictions, file_prefix):

    accuracy = accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=labels,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    correct = int(
        np.sum(y_test == predictions)
    )

    incorrect = int(
        np.sum(y_test != predictions)
    )

    print(f"\n===== {name} =====")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print("Correct predictions:", correct)
    print("Incorrect predictions:", incorrect)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=emotion_names,
        zero_division=0
    ))

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=emotion_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / f"{file_prefix}_report.csv"
    )

    pd.DataFrame(
        cm,
        index=emotion_names,
        columns=emotion_names
    ).to_csv(
        RESULTS_DIR / f"{file_prefix}_confusion_matrix.csv"
    )

    # Confusion matrix plot
    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=emotion_names,
        yticklabels=emotion_names
    )

    plt.title(f"{name}\nTest Confusion Matrix")
    plt.xlabel("Predicted Emotion")
    plt.ylabel("Actual Emotion")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{file_prefix}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    return {
        "Model": name,
        "Test Samples": len(y_test),
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Correct Predictions": correct,
        "Incorrect Predictions": incorrect
    }, cm, report

# 9. Evaluate both models
bow_result, bow_cm, bow_report = evaluate_model(
    "BoW + Logistic Regression",
    bow_predictions,
    "bow_lr"
)

mlp_result, mlp_cm, mlp_report = evaluate_model(
    "Averaged GloVe + MLP",
    mlp_predictions,
    "glove_mlp"
)

# 10. Save final metrics
comparison = pd.DataFrame([
    bow_result,
    mlp_result
])

comparison.to_csv(
    RESULTS_DIR / "final_model_comparison.csv",
    index=False
)

print("\n===== FINAL MODEL COMPARISON =====")
print(comparison.to_string(index=False))

# 11. Save predictions for both models
pd.DataFrame({
    "text": test["text"],
    "actual_label": y_test,
    "bow_prediction": bow_predictions,
    "mlp_prediction": mlp_predictions
}).to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

# 12. Final comparison chart
plot_data = comparison.set_index("Model")[
    ["Accuracy", "Macro F1"]
] * 100

ax = plot_data.plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "seagreen"]
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%")

plt.title("Final Model Comparison on Test Dataset")
plt.ylabel("Score (%)")
plt.xlabel("Model")
plt.ylim(0, 110)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "model_comparison.png",
    dpi=300
)

plt.close()

# 13. Side-by-side confusion matrices
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 7),
    constrained_layout=True
)

common_max = max(
    bow_cm.max(),
    mlp_cm.max()
)

for ax, cm, title in zip(
    axes,
    [bow_cm, mlp_cm],
    ["BoW + Logistic Regression", "GloVe + MLP"]
):

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        vmin=0,
        vmax=common_max,
        xticklabels=emotion_names,
        yticklabels=emotion_names,
        ax=ax,
        cbar=False
    )

    ax.set_title(title)
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("Actual Emotion")

fig.suptitle(
    "Confusion Matrix Comparison - Test Dataset"
)

fig.savefig(
    RESULTS_DIR / "confusion_matrices_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 14. Per-class F1 comparison
per_class = pd.DataFrame({
    "Emotion": emotion_names,
    "BoW + LR": [
        bow_report[e]["f1-score"]
        for e in emotion_names
    ],
    "GloVe + MLP": [
        mlp_report[e]["f1-score"]
        for e in emotion_names
    ]
})

per_class.to_csv(
    RESULTS_DIR / "per_class_f1.csv",
    index=False
)

ax = per_class.set_index("Emotion").plot(
    kind="bar",
    figsize=(12, 6),
    color=["steelblue", "darkorange"]
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8)

plt.title("Test F1-score Comparison per Emotion")
plt.xlabel("Emotion")
plt.ylabel("F1-score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "f1_per_class_comparison.png",
    dpi=300
)

plt.close()

print("\nFinal evaluation completed successfully!")
print("Results saved in:", RESULTS_DIR)
