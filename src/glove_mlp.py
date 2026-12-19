
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Configuration
SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
INPUT_DIM = 100
NUM_CLASSES = 6

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "results" / "averaged_embeddings"

RESULTS_DIR = ROOT / "results" / "glove_mlp"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

emotion_names = [
    "Sadness",
    "Joy",
    "Love",
    "Anger",
    "Fear",
    "Surprise"
]

labels = list(range(NUM_CLASSES))

# 2. Load numerical features
def load_split(name, expected_size):

    with np.load(
        DATA_DIR / f"{name}_embeddings.npz",
        allow_pickle=False
    ) as data:

        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)

    assert X.shape == (expected_size, INPUT_DIM)
    assert y.shape == (expected_size,)
    assert np.isfinite(X).all()
    assert np.isin(y, labels).all()

    return torch.from_numpy(X), torch.from_numpy(y)


X_train, y_train = load_split("train", 15923)
X_valid, y_valid = load_split("validation", 1988)

print("===== DATASET INFORMATION =====")
print("Training shape:", X_train.shape)
print("Validation shape:", X_valid.shape)
print("Device:", device)

# 3. Create DataLoaders
generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

valid_loader = DataLoader(
    TensorDataset(X_valid, y_valid),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# 4. Build MLP architecture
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


model = EmotionMLP().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\n===== MODEL ARCHITECTURE =====")
print(model)
print("Trainable parameters:", total_parameters)

# 5. Evaluation function
def evaluate(loader):

    model.eval()

    total_loss = 0
    predictions = []
    actual_labels = []

    with torch.no_grad():

        for X_batch, y_batch in loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)

            loss = criterion(logits, y_batch)

            total_loss += (
                loss.item() * len(y_batch)
            )

            predicted = logits.argmax(dim=1)

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual_labels.extend(
                y_batch.cpu().numpy()
            )

    metrics = {
        "loss": total_loss / len(loader.dataset),

        "accuracy": accuracy_score(
            actual_labels, predictions
        ),

        "macro_precision": precision_score(
            actual_labels,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            actual_labels,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            actual_labels,
            predictions,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            actual_labels,
            predictions,
            average="weighted",
            zero_division=0
        )
    }

    return metrics, actual_labels, predictions

# 6. Training loop
history = []

best_macro_f1 = -1.0
best_epoch = 0

print("\n===== TRAINING STARTED =====")

for epoch in range(1, EPOCHS + 1):

    model.train()

    running_loss = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        logits = model(X_batch)

        loss = criterion(logits, y_batch)

        loss.backward()
        optimizer.step()

        running_loss += (
            loss.item() * len(y_batch)
        )

    train_loss = running_loss / len(train_loader.dataset)

    validation, _, _ = evaluate(valid_loader)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": validation["loss"],
        "val_accuracy": validation["accuracy"],
        "val_macro_f1": validation["macro_f1"]
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {validation['loss']:.4f} | "
        f"Val Accuracy: {validation['accuracy']:.4f} | "
        f"Val Macro F1: {validation['macro_f1']:.4f}"
    )

    # Save best model using validation Macro F1
    if validation["macro_f1"] > best_macro_f1:

        best_macro_f1 = validation["macro_f1"]
        best_epoch = epoch

        torch.save(
            model.state_dict(),
            RESULTS_DIR / "best_mlp.pt"
        )

# Save final epoch model separately
torch.save(
    model.state_dict(),
    RESULTS_DIR / "last_mlp.pt"
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULTS_DIR / "training_history.csv",
    index=False
)

# 7. Load best checkpoint
model.load_state_dict(
    torch.load(
        RESULTS_DIR / "best_mlp.pt",
        map_location=device,
        weights_only=True
    )
)

# 8. Final validation results
metrics, actual, predicted = evaluate(valid_loader)

print("\n===== BEST MODEL RESULTS =====")
print("Best epoch:", best_epoch)

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        actual,
        predicted,
        labels=labels,
        target_names=emotion_names,
        zero_division=0
    )
)

pd.DataFrame([{
    "model": "Averaged GloVe + MLP",
    "best_epoch": best_epoch,
    "trainable_parameters": total_parameters,
    **metrics
}]).to_csv(
    RESULTS_DIR / "metrics.csv",
    index=False
)

report = classification_report(
    actual,
    predicted,
    labels=labels,
    target_names=emotion_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    RESULTS_DIR / "validation_report.csv"
)

pd.DataFrame({
    "actual_label": actual,
    "predicted_label": predicted
}).to_csv(
    RESULTS_DIR / "validation_predictions.csv",
    index=False
)

# 9. Confusion matrix
cm = confusion_matrix(
    actual,
    predicted,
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

plt.title("GloVe + MLP - Validation Confusion Matrix")
plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# 10. Loss curves
plt.figure(figsize=(10, 6))

plt.plot(
    history_df["epoch"],
    history_df["train_loss"],
    label="Training Loss",
    marker="o"
)

plt.plot(
    history_df["epoch"],
    history_df["val_loss"],
    label="Validation Loss",
    marker="o"
)

plt.axvline(
    best_epoch,
    color="grey",
    linestyle="--",
    label="Best Macro F1 Epoch"
)

plt.title("MLP Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "loss_curves.png",
    dpi=300
)

plt.close()

# 11. Validation performance curves
plt.figure(figsize=(10, 6))

plt.plot(
    history_df["epoch"],
    history_df["val_accuracy"],
    label="Validation Accuracy",
    marker="o"
)

plt.plot(
    history_df["epoch"],
    history_df["val_macro_f1"],
    label="Validation Macro F1",
    marker="o"
)

plt.axvline(
    best_epoch,
    color="grey",
    linestyle="--",
    label="Best Epoch"
)

plt.title("MLP Validation Performance")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "performance_curves.png",
    dpi=300
)

plt.close()

# 12. F1-score per class
scores = [
    report[emotion]["f1-score"]
    for emotion in emotion_names
]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    emotion_names,
    scores,
    color="steelblue"
)

plt.bar_label(
    bars,
    fmt="%.3f"
)

plt.title("MLP F1-score per Emotion")
plt.ylabel("F1-score")
plt.ylim(0, 1.1)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "f1_per_class.png",
    dpi=300
)

plt.close()

print("\nTraining completed successfully!")
print("All results saved in:", RESULTS_DIR)
