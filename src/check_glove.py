from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

GLOVE_PATH = ROOT / "embeddings" / "glove.twitter.27B.100d.txt"

if not GLOVE_PATH.is_file():
    raise FileNotFoundError(GLOVE_PATH)

words = 0
invalid_rows = 0

print("Checking GloVe file...")
print("Please wait...")

with open(GLOVE_PATH, encoding="utf-8") as file:
    for line in file:
        values = line.rstrip("\r\n").split(" ")

        if len(values) != 101:
            invalid_rows += 1
            continue

        try:
            vector = np.asarray(values[1:], dtype=np.float32)

            if not np.isfinite(vector).all():
                raise ValueError()

            words += 1

        except ValueError:
            invalid_rows += 1

print("\n===== GLOVE VERIFICATION =====")
print("File:", GLOVE_PATH.name)
print("Dimensions: 100")
print("Valid word vectors:", words)
print("Invalid rows:", invalid_rows)
print("File size (MB):", round(GLOVE_PATH.stat().st_size / 1e6, 2))

if words == 1193514 and invalid_rows == 0:
    print("Verification: PASSED")
else:
    print("Verification: NEEDS REVIEW")