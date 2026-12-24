"""Cut the labeled recordings into nine groups of similar size."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "final_data"
OUT = HERE / "data"

PIECES = {1: 1, 2: 1, 3: 3, 4: 1, 5: 3}  # labeled file number: how many groups
MARGIN = 0.5 #s


def find_cut(df, target):
    """Ensure that you don't cut data mid-air"""
    t = df["timestamp_us"].to_numpy() / 1e6
    air = t[(df["label"] == "air").to_numpy()]
    for i in sorted(range(1, len(df)), key=lambda i: abs(i - target)):
        if np.abs(air - t[i]).min() >= MARGIN:
            return i
    raise SystemExit("no safe place to cut")


def split(df, n):
    cuts = [find_cut(df, len(df) * k // n) for k in range(1, n)]
    edges = [0] + cuts + [len(df)]
    return [df.iloc[a:b] for a, b in zip(edges, edges[1:])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="overwrite existing groups")
    args = parser.parse_args()

    if list(OUT.glob("group*.csv")) and not args.force:
        raise SystemExit("data/ already has groups, nothing written (--force overwrites)")
    OUT.mkdir(exist_ok=True)

    group = 0
    for number, n in PIECES.items():
        df = pd.read_csv(SOURCE / f"{number}_labeled.csv", dtype=str)
        df["timestamp_us"] = df["timestamp_us"].astype("int64")
        for piece in split(df, n):
            group += 1
            piece.to_csv(OUT / f"group{group}.csv", index=False)
            air = piece["label"] == "air"
            throws = int((air & ~air.shift(fill_value=False)).sum())
            print(f"group{group}.csv: from file {number}, {len(piece)} readings, "
                  f"{throws} throws, {air.mean():.0%} air")


if __name__ == "__main__":
    main()
