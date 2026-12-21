#!/usr/bin/env python3
"""Build a normalized reference/query split from data/raw/covtype.npy.

Outputs in data/<name>/ (format documented in docs/data_format.md):
  ref_x.bin    float32 [n_ref   x 54]  row-major, z-scored
  ref_y.bin    int32   [n_ref]         labels 1..7
  query_x.bin  float32 [n_query x 54]  row-major, z-scored with the REF mean/std
  query_y.bin  int32   [n_query]       true labels (for accuracy only)
  meta.json

Sampling (same as the course setup): seed the legacy NumPy RNG, draw the
reference indices without replacement from all rows, then draw the query
indices without replacement from the remaining rows. Index order is kept.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

N_FEATURES = 54


def split_course(n_total: int, n_ref: int, n_query: int, seed: int):
    if n_ref + n_query > n_total:
        sys.exit(f"n_ref + n_query = {n_ref + n_query} exceeds {n_total} rows")
    rng = np.random.RandomState(seed)  # legacy generator == np.random.seed(seed)
    ref_idx = rng.choice(n_total, size=n_ref, replace=False)
    taken = np.zeros(n_total, dtype=bool)
    taken[ref_idx] = True
    remaining = np.flatnonzero(~taken)
    query_idx = rng.choice(remaining, size=n_query, replace=False)
    return ref_idx, query_idx


def split_full(n_total: int, seed: int):
    """80/20 shuffled split of the whole dataset."""
    perm = np.random.RandomState(seed).permutation(n_total)
    n_ref = int(round(0.8 * n_total))
    return perm[:n_ref], perm[n_ref:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/covtype.npy")
    ap.add_argument("--n-ref", type=int, default=20000)
    ap.add_argument("--n-query", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--full", action="store_true",
                    help="use the whole dataset with an 80/20 split (ignores --n-ref/--n-query)")
    ap.add_argument("--name", help="output folder under data/ (default: 20k_20k_s77 or full_s77)")
    ap.add_argument("--out-root", default="data")
    args = ap.parse_args()

    raw_path = Path(args.raw)
    if not raw_path.exists():
        sys.exit(f"{raw_path} not found; run scripts/download_data.py first")
    raw = np.load(raw_path)
    n_total = raw.shape[0]
    if raw.shape[1] != N_FEATURES + 1:
        sys.exit(f"expected {N_FEATURES + 1} columns, got {raw.shape[1]}")

    if args.full:
        ref_idx, query_idx = split_full(n_total, args.seed)
        default_name = f"full_s{args.seed}"
    else:
        ref_idx, query_idx = split_course(n_total, args.n_ref, args.n_query, args.seed)
        default_name = f"{args.n_ref // 1000}k_{args.n_query // 1000}k_s{args.seed}" \
            if args.n_ref % 1000 == 0 and args.n_query % 1000 == 0 \
            else f"{args.n_ref}_{args.n_query}_s{args.seed}"
    name = args.name or default_name

    ref = raw[ref_idx]
    qry = raw[query_idx]
    ref_x = ref[:, :N_FEATURES].astype(np.float64)
    qry_x = qry[:, :N_FEATURES].astype(np.float64)

    mean = ref_x.mean(axis=0)
    std = ref_x.std(axis=0)  # population std (ddof = 0)
    std[std == 0] = 1.0
    ref_z = ((ref_x - mean) / std).astype(np.float32)
    qry_z = ((qry_x - mean) / std).astype(np.float32)
    ref_y = ref[:, -1].astype(np.int32)
    qry_y = qry[:, -1].astype(np.int32)

    # --- verification ---
    assert ref_z.shape == (len(ref_idx), N_FEATURES) and qry_z.shape == (len(query_idx), N_FEATURES)
    assert len(np.intersect1d(ref_idx, query_idx)) == 0, "reference and query overlap"
    assert len(np.unique(ref_idx)) == len(ref_idx) and len(np.unique(query_idx)) == len(query_idx)
    assert np.isfinite(ref_z).all() and np.isfinite(qry_z).all()
    assert ref_y.min() >= 1 and ref_y.max() <= 7 and qry_y.min() >= 1 and qry_y.max() <= 7
    assert np.allclose(ref_z.astype(np.float64).mean(axis=0), 0, atol=1e-4)

    out = Path(args.out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    ref_z.tofile(out / "ref_x.bin")
    ref_y.tofile(out / "ref_y.bin")
    qry_z.tofile(out / "query_x.bin")
    qry_y.tofile(out / "query_y.bin")

    meta = {
        "name": name,
        "source": str(raw_path),
        "seed": args.seed,
        "mode": "full_80_20" if args.full else "course",
        "n_total": int(n_total),
        "n_ref": int(len(ref_idx)),
        "n_query": int(len(query_idx)),
        "n_features": N_FEATURES,
        "n_classes": 7,
        "label_min": 1,
        "dtype_x": "float32",
        "dtype_y": "int32",
        "layout": "row-major [n, n_features]",
        "mean": mean.tolist(),
        "std": std.tolist(),
        "ref_class_counts": {str(c): int((ref_y == c).sum()) for c in range(1, 8)},
        "query_class_counts": {str(c): int((qry_y == c).sum()) for c in range(1, 8)},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    for f, n, cols in [("ref_x.bin", len(ref_idx), N_FEATURES), ("ref_y.bin", len(ref_idx), 1),
                       ("query_x.bin", len(query_idx), N_FEATURES), ("query_y.bin", len(query_idx), 1)]:
        size = (out / f).stat().st_size
        assert size == n * cols * 4, f"{f}: {size} bytes, expected {n * cols * 4}"
    print(f"wrote {out}/  n_ref={len(ref_idx)} n_query={len(query_idx)} (sizes verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
