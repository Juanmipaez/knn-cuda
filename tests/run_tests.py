#!/usr/bin/env python3
"""Run knn_cpu, knn_omp, knn_cuda_v0 and knn_cuda_v1 on the tiny test cases and compare everything.

For every case and every k:
  1. the NumPy oracle (an independent implementation of the spec) must equal the
     hand-derived labels, when the case has them;
  2. knn_cpu must equal the oracle;
  3. knn_omp, for several thread counts and both schedules (more threads than queries
     included), must equal the oracle, and its own --check must report 0 mismatches;
  4. knn_cuda_v0, for several launch configs (including ones with far fewer threads
     than queries, to exercise the grid-stride loop), must equal the oracle, and its
     own --check against the CPU labels must report 0 mismatches.
Plus a few checks on the CLIs: a wrong --check file exits 3, a bad k exits 2.

Datasets are written to build/tests/ (not committed). Exit code 0 = all passed.
Usage: python tests/run_tests.py [--build build] [--cpu-only]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cases import all_cases  # noqa: E402

OMP_CONFIGS = [(1, 16), (3, 1), (24, 16), (4, 0)]  # (threads, chunk); chunk 0 = static schedule
CUDA_CONFIGS = [(160, 128), (1, 2)]  # (blocks, threads); the second has 2 threads for many queries
MAX_LABELS = 16


def oracle(ref_x, ref_y, query_x, k):
    """The spec, in NumPy. Same float32 operation order as the C code: per query,
    d = sum over features in index order of (q-r)^2, no FMA. A stable sort keeps the
    lower reference index first among equal distances."""
    out = np.empty(len(query_x), dtype=np.int32)
    for i, q in enumerate(query_x):
        d = np.zeros(len(ref_x), dtype=np.float32)
        for f in range(ref_x.shape[1]):
            diff = q[f] - ref_x[:, f]
            d += diff * diff
        nn = np.argsort(d, kind="stable")[:k]
        votes = np.bincount(ref_y[nn], minlength=MAX_LABELS)
        out[i] = np.argmax(votes)  # first maximum = smallest label
    return out


def write_case(root, c):
    d = os.path.join(root, c["name"])
    os.makedirs(d, exist_ok=True)
    c["ref_x"].astype("<f4").tofile(os.path.join(d, "ref_x.bin"))
    c["ref_y"].astype("<i4").tofile(os.path.join(d, "ref_y.bin"))
    c["query_x"].astype("<f4").tofile(os.path.join(d, "query_x.bin"))
    # query labels only feed the accuracy line, which is not under test here
    np.zeros(len(c["query_x"]), dtype="<i4").tofile(os.path.join(d, "query_y.bin"))
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(dict(name=c["name"], n_ref=len(c["ref_x"]), n_query=len(c["query_x"]),
                       n_features=c["ref_x"].shape[1]), f)
    return d


class Runner:
    def __init__(self):
        self.passed = 0
        self.failed = []

    def check(self, ok, what, detail=""):
        if ok:
            self.passed += 1
        else:
            self.failed.append(what)
            print(f"FAIL  {what}  {detail}")

    def labels_equal(self, got, want, what):
        got, want = np.asarray(got), np.asarray(want)
        bad = np.flatnonzero(got != want)
        detail = ""
        if len(bad):
            i = bad[:5]
            detail = f"{len(bad)} differ; first queries {i.tolist()}: got {got[i].tolist()} want {want[i].tolist()}"
        self.check(len(bad) == 0, what, detail)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="build")
    ap.add_argument("--cpu-only", action="store_true", help="skip the CUDA binary (machine without a GPU)")
    args = ap.parse_args()

    cpu_bin = os.path.join(args.build, "knn_cpu")
    omp_bin = os.path.join(args.build, "knn_omp")
    cuda_bin = os.path.join(args.build, "knn_cuda_v0")
    v1_bin = os.path.join(args.build, "knn_cuda_v1")
    v2_bin = os.path.join(args.build, "knn_cuda_v2")
    for b in [cpu_bin, omp_bin] + ([] if args.cpu_only else [cuda_bin, v1_bin, v2_bin]):
        if not os.path.exists(b):
            sys.exit(f"{b} not found: run `make` first")

    root = os.path.join(args.build, "tests")
    os.makedirs(root, exist_ok=True)
    t = Runner()
    first_dir, first_k = None, None

    for c in all_cases():
        d = write_case(root, c)
        n_ref = len(c["ref_x"])
        for k in c["ks"]:
            tag = f"{c['name']} k={k}"
            want = oracle(c["ref_x"], c["ref_y"], c["query_x"], k)
            if c["expected"] and k in c["expected"]:
                t.labels_equal(want, c["expected"][k], f"{tag}: oracle vs hand-derived labels")

            cpu_out = os.path.join(root, f"{c['name']}_k{k}_cpu.bin")
            r = run([cpu_bin, "--data", d, "--k", str(k), "--reps", "1", "--no-csv", "--out-labels", cpu_out])
            t.check(r.returncode == 0, f"{tag}: knn_cpu exits 0", r.stderr.strip())
            if r.returncode != 0:
                continue
            cpu_labels = np.fromfile(cpu_out, dtype="<i4")
            t.labels_equal(cpu_labels, want, f"{tag}: knn_cpu vs oracle")
            if first_dir is None:
                first_dir, first_k = d, (k, cpu_out, n_ref)

            for threads, chunk in OMP_CONFIGS:
                omp_out = os.path.join(root, f"{c['name']}_k{k}_omp.bin")
                r = run([omp_bin, "--data", d, "--k", str(k), "--threads", str(threads), "--chunk", str(chunk),
                         "--reps", "1", "--no-csv", "--check", cpu_out, "--out-labels", omp_out])
                t.check(r.returncode == 0, f"{tag} {threads} threads chunk {chunk}: knn_omp exits 0 (--check clean)",
                        f"exit {r.returncode}: {r.stdout.strip()} {r.stderr.strip()}")
                if os.path.exists(omp_out):
                    t.labels_equal(np.fromfile(omp_out, dtype="<i4"), want, f"{tag} {threads} threads chunk {chunk}: knn_omp vs oracle")

            if args.cpu_only:
                continue
            for blocks, threads in CUDA_CONFIGS:
                gpu_out = os.path.join(root, f"{c['name']}_k{k}_gpu.bin")
                r = run([cuda_bin, "--data", d, "--k", str(k), "--blocks", str(blocks), "--threads", str(threads),
                         "--reps", "1", "--no-csv", "--check", cpu_out, "--out-labels", gpu_out])
                t.check(r.returncode == 0, f"{tag} <<<{blocks},{threads}>>>: knn_cuda_v0 exits 0 (--check clean)",
                        f"exit {r.returncode}: {r.stdout.strip()} {r.stderr.strip()}")
                if os.path.exists(gpu_out):
                    t.labels_equal(np.fromfile(gpu_out, dtype="<i4"), want, f"{tag} <<<{blocks},{threads}>>>: cuda v0 vs oracle")

            # v1 is compiled for 54 features: run it on the 54-feature cases (tile tail 300 = 2*128 + 44,
            # query count not a multiple of the block size), and check it refuses anything else.
            for blocks, threads in CUDA_CONFIGS:
                gpu_out = os.path.join(root, f"{c['name']}_k{k}_gpu_v1.bin")
                if os.path.exists(gpu_out):
                    os.remove(gpu_out)
                r = run([v1_bin, "--data", d, "--k", str(k), "--blocks", str(blocks), "--threads", str(threads),
                         "--reps", "1", "--no-csv", "--check", cpu_out, "--out-labels", gpu_out])
                if c["ref_x"].shape[1] != 54:
                    t.check(r.returncode == 2, f"{tag}: knn_cuda_v1 rejects {c['ref_x'].shape[1]} features with exit 2",
                            f"exit {r.returncode}")
                    break
                t.check(r.returncode == 0, f"{tag} <<<{blocks},{threads}>>>: knn_cuda_v1 exits 0 (--check clean)",
                        f"exit {r.returncode}: {r.stdout.strip()} {r.stderr.strip()}")
                if os.path.exists(gpu_out):
                    t.labels_equal(np.fromfile(gpu_out, dtype="<i4"), want, f"{tag} <<<{blocks},{threads}>>>: cuda v1 vs oracle")

            # v2 (GEMM + top-k), both GEMMs, with chunks that do not divide n_query. Its rounding
            # differs from the CPU, so --check tolerates near-ties (exit 0) but fails on real errors;
            # the hand-checked cases have exact integer distances, so labels must match the oracle.
            for gemm in ("own", "cublas"):
                for chunk in (1, 7, 0):
                    gpu_out = os.path.join(root, f"{c['name']}_k{k}_gpu_v2.bin")
                    if os.path.exists(gpu_out):
                        os.remove(gpu_out)
                    r = run([v2_bin, "--data", d, "--k", str(k), "--gemm", gemm, "--chunk", str(chunk),
                             "--reps", "1", "--no-csv", "--check", cpu_out, "--out-labels", gpu_out])
                    t.check(r.returncode == 0, f"{tag} {gemm} chunk={chunk}: knn_cuda_v2 exits 0 (--check clean)",
                            f"exit {r.returncode}: {r.stdout.strip()} {r.stderr.strip()}")
                    if os.path.exists(gpu_out):
                        t.labels_equal(np.fromfile(gpu_out, dtype="<i4"), want, f"{tag} {gemm} chunk={chunk}: cuda v2 vs oracle")

    # ---- CLI behaviour ------------------------------------------------------
    if first_dir:
        k, cpu_out, n_ref = first_k
        bad = np.fromfile(cpu_out, dtype="<i4")
        bad[0] += 1  # corrupt one label
        bad_path = os.path.join(root, "corrupted_labels.bin")
        bad.astype("<i4").tofile(bad_path)
        for name, binary in [("knn_cpu", cpu_bin), ("knn_omp", omp_bin), ("knn_cuda_v0", cuda_bin), ("knn_cuda_v1", v1_bin), ("knn_cuda_v2", v2_bin)]:
            if args.cpu_only and name != "knn_cpu":
                continue
            for badk in (0, n_ref + 1):
                r = run([binary, "--data", first_dir, "--k", str(badk), "--no-csv"])
                t.check(r.returncode == 2, f"{name}: k={badk} (n_ref={n_ref}) is rejected with exit 2", f"exit {r.returncode}")
        r = run([omp_bin, "--data", first_dir, "--k", str(k), "--reps", "1", "--no-csv", "--check", bad_path])
        t.check(r.returncode == 3 and "mismatches vs CPU=1" in r.stdout,
                "knn_omp: --check with a corrupted file reports 1 mismatch and exits 3",
                f"exit {r.returncode}: {r.stdout.strip()}")
        if not args.cpu_only:
            r = run([cuda_bin, "--data", first_dir, "--k", str(k), "--reps", "1", "--no-csv", "--check", bad_path])
            t.check(r.returncode == 3 and "mismatches vs CPU=1" in r.stdout,
                    "knn_cuda_v0: --check with a corrupted file reports 1 mismatch and exits 3",
                    f"exit {r.returncode}: {r.stdout.strip()}")

    total = t.passed + len(t.failed)
    print(f"{t.passed}/{total} checks passed" + ("" if not t.failed else f", {len(t.failed)} FAILED"))
    sys.exit(1 if t.failed else 0)


if __name__ == "__main__":
    main()
