#!/usr/bin/env python3
"""Download the Forest Cover Type dataset into data/raw/covtype.npy.

Primary source: UCI direct download (no account needed). Fallback: kagglehub.
The result is one int32 array of shape (581012, 55): 54 features, then the
label (1..7) in the last column, in the original row order.
"""
import argparse
import gzip
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

UCI_URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
N_ROWS, N_COLS = 581_012, 55


def from_uci() -> np.ndarray:
    print(f"downloading {UCI_URL}")
    with urllib.request.urlopen(UCI_URL, timeout=120) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        member = next(n for n in z.namelist() if n.startswith("covtype.data"))
        raw = z.read(member)
    if member.endswith(".gz"):
        raw = gzip.decompress(raw)
    return np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.int32)


def from_kaggle() -> np.ndarray:
    import kagglehub
    import pandas as pd

    folder = kagglehub.dataset_download("uciml/forest-cover-type-dataset")
    df = pd.read_csv(Path(folder) / "covtype.csv")
    return df.to_numpy(dtype=np.int32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/raw/covtype.npy")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} already exists (use --force to re-download)")
        return 0

    try:
        data = from_uci()
    except Exception as e:  # network, format, ...
        print(f"UCI download failed ({e}); trying kagglehub", file=sys.stderr)
        data = from_kaggle()

    if data.shape != (N_ROWS, N_COLS):
        sys.exit(f"unexpected shape {data.shape}, expected {(N_ROWS, N_COLS)}")
    if set(np.unique(data[:, -1])) != set(range(1, 8)):
        sys.exit("labels are not exactly 1..7")

    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, data)
    print(f"saved {out}: {data.shape[0]} rows x {data.shape[1]} cols")
    return 0


if __name__ == "__main__":
    sys.exit(main())
