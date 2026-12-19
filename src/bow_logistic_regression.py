
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Project paths
ROOT = Path(__file__).resolve().parent

if ROOT.name == "src":
    ROOT = ROOT.parent

DATA_DIR = ROOT / "dataset" / "final"
RESULTS_DIR = ROOT / "results" / "bow_lr"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TEXT_COLUMN = "text"

# 2. Load datasets
train = pd.read_csv(DATA_DIR / "train_final.csv")
valid = pd.read_csv(DATA_DIR / "validation_final.csv")
test = pd.read_csv(DATA_DIR / "test_final.csv")

emotion_names = [
    "Sadness",
    "Joy",
    "Love",
    "Anger",
    "Fear",
    "Surprise"
]

labels = [0, 1, 2, 3, 4, 5]

# 3. Basic text preprocessing
def preprocess(texts):
    return (
        texts.astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

for name, df in [
    ("Train", train),
    ("Validation", valid),
    ("Test", test)
]:
    if df[TEXT_COLUMN].isna().any():
        raise ValueError(f"Missing texts in {name}")

    if not df["label"].isin(labels).all():
        raise ValueError(f"Invalid labels in {name}")

    if preprocess(df[TEXT_COLUMN]).eq("").any():
        raise ValueError(f"Empty texts in {name}")

X_train = preprocess(train[TEXT_COLUMN])
X_valid = preprocess(valid[TEXT_COLUMN])
X_test = preprocess(test[TEXT_COLUMN])

y_train = train["label"]
y_valid = valid["label"]
y_test = test["label"]

print("\n===== DATASET SIZE =====")
print("Train:", len(X_train))
print("Validation:", len(X_valid))
print("Test:", len(X_test))

# 4. Build the baseline pipeline
model = Pipeline([
    (
        "vectorizer",
        CountVectorizer(
            lowercase=True,
            ngram_range=(1, 1),
            token_pattern=r"(?u)\b\w+\b"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            class_weight=None,
            random_state=42
        )
    )
])

# 5. Train the model
print("\nTraining Bag of Words + Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed!")

vocabulary_size = len(
    model.named_steps["vectorizer"].vocabulary_
)

print("Vocabulary size:", vocabulary_size)

# 6. Evaluation
def evaluate(X, y, split_name):

    predictions = model.predict(X)

    metrics = {
        "Split": split_name,

        "Accuracy": accuracy_score(
            y, predictions
        ),

        "Macro Precision": precision_score(
            y, predictions,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "Macro Recall": recall_score(
            y, predictions,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "Macro F1": f1_score(
            y, predictions,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "Weighted F1": f1_score(
            y, predictions,
            average="weighted",
            zero_division=0
        )
    }

    print(f"\n===== {split_name.upper()} RESULTS =====")

    for metric, value in metrics.items():
        if metric != "Split":
            print(f"{metric}: {value:.4f}")

    report = classification_report(
        y,
        predictions,
        labels=labels,
        target_names=emotion_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    report_dict = classification_report(
        y,
        predictions,
        labels=labels,
        target_names=emotion_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report_dict).transpose().to_csv(
        RESULTS_DIR / f"{split_name}_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y,
        predictions,
        labels=labels
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=emotion_names,
        yticklabels=emotion_names
    )

    plt.title(
        f"BoW + Logistic Regression - {split_name}"
    )

    plt.xlabel("Predicted Emotion")
    plt.ylabel("Actual Emotion")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{split_name}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    pd.DataFrame({
        "text": X.to_numpy(),
        "actual_label": y.to_numpy(),
        "predicted_label": predictions
    }).to_csv(
        RESULTS_DIR / f"{split_name}_predictions.csv",
        index=False
    )

    return metrics

# Evaluate on validation data
valid_metrics = evaluate(
    X_valid, y_valid, "validation"
)

# Keep test set untouched until final evaluation
FINAL_TEST_EVALUATION = False

results = [valid_metrics]

if FINAL_TEST_EVALUATION:
    test_metrics = evaluate(
        X_test, y_test, "test"
    )
    results.append(test_metrics)

pd.DataFrame(results).to_csv(
    RESULTS_DIR / "metrics.csv",
    index=False
)

# 7. Save the trained pipeline
joblib.dump(
    model,
    RESULTS_DIR / "bow_logistic_regression.joblib"
)

# 8. Predict an example tweet
sample = pd.Series(["I feel very happy today"])

prediction = model.predict(preprocess(sample))[0]

print("\n===== EXAMPLE PREDICTION =====")
print("Tweet:", sample.iloc[0])
print("Predicted emotion:", emotion_names[int(prediction)])

print("\nAll results saved in:")
print(RESULTS_DIR)
