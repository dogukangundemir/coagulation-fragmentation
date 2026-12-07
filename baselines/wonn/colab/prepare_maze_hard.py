"""Convert HF sapientinc/maze-30x30-hard-1k CSVs into the .npy layout the WONN
repo's maze/data.py expects: <out>/<split>/all__inputs.npy and all__labels.npy,
each [N, 900] int64 with raw cell codes
0=pad, 1=wall('#'), 2=free(' '), 3=start('S'), 4=goal('G'), 5=path('o').
Inputs are built from the question grid, labels from the answer grid.
No WONN repo files are modified.
"""
import argparse
import csv
import os

import numpy as np

RAW_PAD = 0
RAW_WALL = 1
RAW_FREE = 2
RAW_START = 3
RAW_GOAL = 4
RAW_PATH = 5

CHAR_TO_CODE = {
    "#": RAW_WALL,
    " ": RAW_FREE,
    "S": RAW_START,
    "G": RAW_GOAL,
    "o": RAW_PATH,
}

HF_ID = "sapientinc/maze-30x30-hard-1k"


def encode(grid: str, n_cells: int, allow_path: bool) -> np.ndarray:
    if len(grid) != n_cells:
        raise ValueError(f"expected {n_cells}-char grid, got {len(grid)}")
    out = np.full((n_cells,), RAW_PAD, dtype=np.int64)
    for i, ch in enumerate(grid):
        code = CHAR_TO_CODE[ch]
        if code == RAW_PATH and not allow_path:
            raise ValueError("question grid unexpectedly contains 'o'")
        out[i] = code
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output data root for WONN maze")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    for split in args.splits:
        csv_path = hf_hub_download(repo_id=HF_ID, filename=f"{split}.csv", repo_type="dataset")
        with open(csv_path, newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            if header != ["source", "question", "answer", "rating"]:
                raise ValueError(f"unexpected header: {header}")
            inputs, labels = [], []
            for rec in reader:
                if not rec:
                    continue
                source, question, answer, rating = rec
                inputs.append(encode(question, 900, allow_path=False))
                labels.append(encode(answer, 900, allow_path=True))

        inputs = np.stack(inputs)
        labels = np.stack(labels)
        split_dir = os.path.join(args.out, split)
        os.makedirs(split_dir, exist_ok=True)
        np.save(os.path.join(split_dir, "all__inputs.npy"), inputs)
        np.save(os.path.join(split_dir, "all__labels.npy"), labels)
        print(f"{split}: inputs {inputs.shape} labels {labels.shape} -> {split_dir}")


if __name__ == "__main__":
    main()
