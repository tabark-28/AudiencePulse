from datasets import load_dataset
from pathlib import Path

dataset = load_dataset("dair-ai/emotion", "split")

Path("dataset").mkdir(exist_ok=True)

for split in ["train", "validation", "test"]:
    df = dataset[split].to_pandas()
    df.to_csv(f"dataset/{split}.csv", index=False)
    print(f"{split}: {len(df)} samples")

print("Download completed successfully!")