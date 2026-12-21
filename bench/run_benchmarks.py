#!/usr/bin/env python3
"""Benchmark sweep for knn-cuda.

Runs every implementation x k x config combination of a sweep, one process per
point, and appends one row per point to results/sweep.csv (only this harness
writes that file). A point already present in the CSV is skipped, so an
interrupted sweep can simply be started again.

Sweeps (see SWEEPS below):
  k        every implementation at its best known config, k in {3,15,30,60}
  threads  OpenMP thread scaling 1..24, plus static vs dynamic scheduling (k=3)
  launch   CUDA v0/v1 launch-config grid, blocks x threads (k=3)
  chunk    CUDA v2 (own and cuBLAS GEMM) query-chunk size (k=3)
  all      the four above (default)

Full-dataset sweeps (use with --data data/full_s77; not part of "all"):
  full      OpenMP, v0, v1, v2-own, v2-cublas for k in {3,15,30,60}. OpenMP runs first and, as the
            single-thread CPU is too slow here, writes the reference labels (omp_<dataset>_k<k>.bin)
            that every other point is checked against.
  fullchunk v2 query-chunk size (k=3)
  fullacc   accuracy vs k with v2-cublas (k up to 151); points whose k is not in {3,15,30,60}
            have no reference labels and run without --check
  fullcpu   single-thread CPU, k=3 only (about 20 min per run: start it last)

Examples:
  python bench/run_benchmarks.py --dry-run
  python bench/run_benchmarks.py --sweep launch --reps 5
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
LABELS = ROOT / "results" / "labels"

KS = [3, 15, 30, 60]
OMP_THREADS = list(range(1, 25))
OMP_CHUNK = 16
CUDA_BLOCKS = [20, 40, 80, 160, 320, 640, 1280]
CUDA_THREADS = [32, 64, 128, 256, 512, 1024]
V1_MAX_THREADS = 512  # v1 uses 96 registers/thread: 1024-thread blocks cannot launch
CUDA_DEFAULT = (160, 128)  # the course configuration
V2_GEMMS = ["own", "cublas"]
V2_CHUNK = 4096  # default chunk of the k sweep
V2_CHUNKS = [256, 512, 1024, 2048, 4096, 8192, 20000]
FULL_CHUNK = 2048  # v2 chunk on the full split: 3.8 GB block; 4096 (7.6 GB) leaves almost no VRAM free
FULL_CHUNKS = [256, 512, 1024, 2048, 4096]
FULL_CPU_KS = [3]
ACC_KS = [1, 3, 5, 7, 9, 11, 15, 21, 31, 45, 61, 91, 121, 151]  # v2 shared memory limits k to ~190

KEY_FIELDS = ("implementation", "variant", "dataset", "k", "config")


class Job:
    """One benchmark point: what the CSV key looks like and how to run it."""

    def __init__(self, impl, variant, k, config, args, check=True):
        self.impl, self.variant, self.k, self.config = impl, variant, k, config
        self.args = args  # implementation-specific CLI args
        self.check = check  # False: no reference labels exist for this point, report accuracy only

    def key(self, dataset):
        return (self.impl, self.variant, dataset, str(self.k), self.config)

    def __str__(self):
        return f"{self.impl}/{self.variant} k={self.k} [{self.config}]"


def labels_path(dataset, k):
    return LABELS / f"cpu_{dataset}_k{k}.bin"


def omp_labels_path(dataset, k):
    return LABELS / f"omp_{dataset}_k{k}.bin"


def reference_labels(dataset, k):
    """Single-thread CPU labels if they exist, else the OpenMP ones (full dataset), else None."""
    for p in (labels_path(dataset, k), omp_labels_path(dataset, k)):
        if p.exists():
            return p
    return None


def cpu_job(k):
    return Job("cpu", "ref", k, "1 thread", [])


def omp_job(k, threads, chunk=OMP_CHUNK):
    sched = f"dynamic:{chunk}" if chunk > 0 else "static"
    return Job("omp", "ref", k, f"{threads} threads {sched}",
               ["--threads", str(threads), "--chunk", str(chunk)])


def cuda_job(k, blocks, threads, variant="v0"):
    return Job("cuda", variant, k, f"{blocks}x{threads}",
               ["--blocks", str(blocks), "--threads", str(threads)])


def v2_job(k, gemm, chunk=V2_CHUNK, check=True):
    return Job("cuda", f"v2-{gemm}", k, f"{gemm} chunk{chunk}", ["--gemm", gemm, "--chunk", str(chunk)], check)


def sweep_k():
    jobs = []
    for k in KS:
        jobs += [cpu_job(k), omp_job(k, 24), cuda_job(k, *CUDA_DEFAULT),
                 cuda_job(k, *CUDA_DEFAULT, variant="v1")]
        jobs += [v2_job(k, g) for g in V2_GEMMS]
    return jobs


def sweep_threads():
    jobs = [omp_job(3, t) for t in OMP_THREADS]
    jobs += [omp_job(3, t, chunk=0) for t in (8, 16, 24)]
    return jobs


def sweep_launch():
    return [cuda_job(3, b, t, v) for v in ("v0", "v1") for b in CUDA_BLOCKS for t in CUDA_THREADS
            if not (v == "v1" and t > V1_MAX_THREADS)]


def sweep_chunk():
    return [v2_job(3, g, c) for g in V2_GEMMS for c in V2_CHUNKS]


def sweep_full():
    jobs = []
    for k in KS:
        jobs += [omp_job(k, 24), cuda_job(k, *CUDA_DEFAULT), cuda_job(k, *CUDA_DEFAULT, variant="v1")]
        jobs += [v2_job(k, g, FULL_CHUNK) for g in V2_GEMMS]
    return jobs


def sweep_fullchunk():
    return [v2_job(3, g, c) for g in V2_GEMMS for c in FULL_CHUNKS]


def sweep_fullacc():
    return [v2_job(k, "cublas", FULL_CHUNK, check=k in KS) for k in ACC_KS]


def sweep_fullcpu():
    return [cpu_job(k) for k in FULL_CPU_KS]


SWEEPS = {"k": sweep_k, "threads": sweep_threads, "launch": sweep_launch, "chunk": sweep_chunk}
FULL_SWEEPS = {"full": sweep_full, "fullchunk": sweep_fullchunk, "fullacc": sweep_fullacc,
               "fullcpu": sweep_fullcpu}
ALL_SWEEPS = {**SWEEPS, **FULL_SWEEPS}


def binary(job):
    return BUILD / {"cpu": "knn_cpu", "omp": "knn_omp", "cuda": f"knn_cuda_{job.variant.split('-')[0]}"}[job.impl]


def load_done(csv_path):
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="") as f:
        return {tuple(row[c] for c in KEY_FIELDS) for row in csv.DictReader(f)}


def command(job, data, dataset, reps, csv_path):
    cmd = [str(binary(job)), "--data", str(data), "--k", str(job.k),
           "--reps", str(reps), "--results", str(csv_path)] + job.args
    ref = reference_labels(dataset, job.k)
    if job.impl == "cpu":
        cmd += ["--out-labels", str(labels_path(dataset, job.k))]
    elif ref is None and job.impl == "omp":
        cmd += ["--out-labels", str(omp_labels_path(dataset, job.k))]  # becomes the reference
    elif job.check:
        cmd += ["--check", str(ref)]
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", choices=[*ALL_SWEEPS, "all"], default="all")
    ap.add_argument("--data", default="data/20k_20k_s77", help="split folder (default: course setup)")
    ap.add_argument("--reps", type=int, default=3, help="timed runs per point; the median is kept")
    ap.add_argument("--results", default="results/sweep.csv")
    ap.add_argument("--skip-cpu", action="store_true",
                    help="do not run the single-thread CPU points (needs the label files to exist)")
    ap.add_argument("--dry-run", action="store_true", help="list what would run, run nothing")
    a = ap.parse_args()

    data = (ROOT / a.data).resolve()
    dataset = data.name
    csv_path = (ROOT / a.results).resolve()
    names = list(SWEEPS) if a.sweep == "all" else [a.sweep]

    # Build the job list: de-duplicate points shared between sweeps, CPU first so labels exist.
    jobs, seen = [], set()
    for n in names:
        for j in ALL_SWEEPS[n]():
            if j.key(dataset) not in seen:
                seen.add(j.key(dataset))
                jobs.append(j)
    jobs.sort(key=lambda j: j.impl != "cpu")
    if a.skip_cpu:
        jobs = [j for j in jobs if j.impl != "cpu"]

    done = load_done(csv_path)
    todo = [j for j in jobs if j.key(dataset) not in done]
    print(f"{len(jobs)} points in sweep '{a.sweep}', {len(jobs) - len(todo)} already in {csv_path.name}, "
          f"{len(todo)} to run")

    if not a.dry_run:
        missing = sorted({binary(j).name for j in todo if not binary(j).exists()})
        if missing:
            sys.exit(f"missing binaries {missing}: run `make` first")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        LABELS.mkdir(parents=True, exist_ok=True)

    failed = []
    for n, job in enumerate(todo, 1):
        cmd = command(job, data, dataset, a.reps, csv_path)
        print(f"[{n}/{len(todo)}] {job}", flush=True)
        if a.dry_run:
            print("   ", " ".join(cmd))
            continue
        if job.impl not in ("cpu", "omp") and job.check and reference_labels(dataset, job.k) is None:
            sys.exit(f"no reference labels for k={job.k}: run the cpu (or, on the full split, omp) points first")
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            failed.append((job, r.returncode))
            print(f"    FAILED (exit {r.returncode}):\n{r.stdout}{r.stderr}", file=sys.stderr)

    if failed:
        print(f"\n{len(failed)} point(s) failed; exit 3 means the labels differ from the CPU reference:")
        for job, rc in failed:
            print(f"  {job} -> exit {rc}")
        sys.exit(1)
    print("done")


if __name__ == "__main__":
    main()
