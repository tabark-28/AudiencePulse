from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

path = ROOT / "embeddings" / "glove.twitter.27B.100d.txt"

with open(path, encoding="utf-8") as file:

    for number, line in enumerate(file, start=1):

        parts = line.strip().split()

        try:
            if len(parts) != 101:
                raise ValueError("Unexpected number of fields")

            vector = np.asarray(parts[1:], dtype=np.float32)

            if not np.isfinite(vector).all():
                raise ValueError("Non-finite values")

        except ValueError as error:

            print("\n===== INVALID ROW =====")
            print("Line number:", number)
            print("Number of fields:", len(parts))
            print("Reason:", error)
            print("Content preview:", repr(line[:200]))
            print("ASCII space fields:",
                  len(line.rstrip("\r\n").split(" ")))