#!/usr/bin/env python3
"""Cross-check the CPU reference labels against scikit-learn's brute-force kNN.

For each k, the labels saved by knn_cpu (results/labels/cpu_<split>_k<K>.bin) are compared
with the vote over scikit-learn's k nearest neighbours (float64, exact squared Euclidean).

sklearn breaks distance ties differently from our spec (lower reference index), and our
distances are float32 while sklearn's are float64, so a label can legitimately differ ONLY
when the k-th and (k+1)-th neighbours are tied (or nearly so): then "the k nearest" is not
a unique set. For every query where the labels differ, we ask for that boundary gap:
    gap = (d[k] - d[k-1]) / d[k]      (0-indexed sorted distances)
  - gap <= --tol (default 1e-5, ~ float32 rounding of a 54-term sum): a genuine near-tie, reported;
  - gap  > --tol: a REAL mismatch -> exit code 1.
We also check that sklearn's own top-k vote agrees on queries with a clear gap, and print
both accuracies. Needs numpy + scikit-learn (see requirements.txt).

Usage: python tests/check_sklearn.py [--data data/20k_20k_s77] [--ks 3 15 30 60]
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.neighbors import NearestNeighbors


def load_split(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    nf = meta["n_features"]
    ld = lambda name, dt, shape: np.fromfile(os.path.join(path, name), dtype=dt).reshape(shape)
    return (ld("ref_x.bin", "<f4", (meta["n_ref"], nf)), ld("ref_y.bin", "<i4", (meta["n_ref"],)),
            ld("query_x.bin", "<f4", (meta["n_query"], nf)), ld("query_y.bin", "<i4", (meta["n_query"],)))


def vote(labels):
    """labels: [n_query, k] -> most frequent label, smallest on ties."""
    n = labels.shape[0]
    counts = np.zeros((n, 16), dtype=np.int32)
    for j in range(labels.shape[1]):
        np.add.at(counts, (np.arange(n), labels[:, j]), 1)
    return counts.argmax(axis=1)  # first max = smallest label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/20k_20k_s77")
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 15, 30, 60])
    ap.add_argument("--labels-dir", default="results/labels")
    ap.add_argument("--tol", type=float, default=1e-5, help="relative gap that still counts as a near-tie")
    args = ap.parse_args()

    name = os.path.basename(os.path.normpath(args.data))
    ref_x, ref_y, query_x, query_y = load_split(args.data)
    kmax = max(args.ks)
    if kmax + 1 > len(ref_x):
        sys.exit("k + 1 must not exceed n_ref")

    # one search for all k: sorted distances and indices of the kmax+1 nearest (float64 inputs)
    nn = NearestNeighbors(n_neighbors=kmax + 1, algorithm="brute", metric="sqeuclidean")
    nn.fit(ref_x.astype(np.float64))
    dist, idx = nn.kneighbors(query_x.astype(np.float64))

    failed = False
    print(f"{name}: {len(query_x)} queries, {len(ref_x)} references, tol={args.tol:g}")
    for k in args.ks:
        path = os.path.join(args.labels_dir, f"cpu_{name}_k{k}.bin")
        if not os.path.exists(path):
            print(f"k={k}: {path} missing (run build/knn_cpu --k {k} --out-labels {path})")
            failed = True
            continue
        ours = np.fromfile(path, dtype="<i4")
        sk = vote(ref_y[idx[:, :k]])
        gap = (dist[:, k] - dist[:, k - 1]) / np.maximum(dist[:, k], 1e-30)
        diff = ours != sk
        near_tie = diff & (gap <= args.tol)
        real = diff & (gap > args.tol)
        acc_ours = float(np.mean(ours == query_y))
        acc_sk = float(np.mean(sk == query_y))
        n_tied = int(np.sum(gap <= args.tol))
        print(f"k={k:<3} accuracy ours={acc_ours:.4f} sklearn={acc_sk:.4f} | "
              f"queries with a tie at the k-th place: {n_tied} | label differences: {int(diff.sum())} "
              f"(near-tie: {int(near_tie.sum())}, real: {int(real.sum())})")
        if real.any():
            failed = True
            for i in np.flatnonzero(real)[:5]:
                print(f"   REAL mismatch query {i}: ours={ours[i]} sklearn={sk[i]} gap={gap[i]:.3g}")
    print("FAILED" if failed else "OK: no label differs from sklearn except near-ties at the k-th neighbour")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
