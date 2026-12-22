# knn-cuda — instructions for Claude Code

## What this project is
Brute-force k-nearest-neighbours classification of the UCI/Kaggle **Forest Cover Type** dataset
(581,012 plots, 54 features, 7 classes), implemented in C (single-thread and OpenMP) and CUDA C,
with a documented optimization ladder and honest benchmarks.

It started as a university course project (Computación Paralela, UNAL, 2026-2) done with
Rusbel Jaramillo and Juan Camilo Marín. **This repo is Juanmi's independent rewrite and extension.**
The original notebook is kept in `notebooks/` for reference only; new code is written from scratch,
in English, and must not copy the old notebook's code verbatim.

The working plan is in `ROADMAP.md`. Work through it one milestone at a time.

## Hard rules
- **Never run `git commit`, `git push`, `git tag`, `git rebase`, `git reset` or anything that writes git history.**
  Juanmi makes every commit himself. Claude must not appear as an author or co-author.
  `git status`, `git diff` and `git log` are fine.
- When a milestone (or a sensible sub-step) is done: stop, summarize what changed, list the files,
  and **propose** a commit message (imperative, English, ≤ 72 chars). Then wait.
  Always state which files the message covers: give the exact `git add <files>` line, or say `git add .` if
  everything pending belongs in that commit. If the work needs several commits, give one `git add` + message per commit.
- Never commit data: `data/`, `*.bin`, `*.csv` from the dataset, and large result dumps stay out of git
  (see `.gitignore`). Small result CSVs in `results/` and plots in `docs/img/` are fine.
- **Never invent numbers.** Every number in the README or docs must come from a file in `results/`
  produced by the benchmark scripts on this machine (or clearly labelled as the Colab T4 course baseline below).
- Keep it simple. No frameworks, no C++ templates. Host code in C11, kernels in CUDA C.
  Libraries allowed where a milestone says so (OpenMP, cuBLAS, Python for data and plots).

## Hardware (Juanmi's laptop)
- GPU: NVIDIA GeForce RTX 5070 Laptop (Blackwell, `sm_120`, check VRAM with `nvidia-smi`, expected ~8 GB)
- CPU: Intel Core Ultra 9 275HX: 24 cores (8 performance + 16 efficient), 24 threads
- OS: CachyOS (Arch-based). CUDA from the `cuda` package (nvcc usually in `/opt/cuda/bin`).
  If nvcc rejects the system gcc, use the gcc version the CUDA package expects via `-ccbin`.
- Builds must also support `make ARCH=sm_75` so the GPU code still runs on a Colab T4.

## Algorithm spec (must hold for every implementation)
- Distance: squared Euclidean over the 54 features, **no square root**.
- Keep the k reference points with the smallest distance; predicted label = most frequent label among them;
  **ties → the smallest label wins**.
- Normalization: z-score each feature with the **reference set's** mean and std (std = 0 → 1),
  applied to both reference and query sets.
- Default split (course setup, for comparability): seed 77, 20,000 reference + 20,000 query plots, disjoint.
  The data scripts must also support arbitrary sizes and the full dataset (80/20 split).
- Keep the true query labels so accuracy can be reported (the course version discarded them).

## Correctness policy
- `knn_cpu` (single thread, straightforward loops) is the reference implementation.
- v0 and v1 GPU kernels must produce **identical labels** to the CPU reference (compile with `-fmad=false` when checking).
- The GEMM-based v2 changes float rounding, so near-ties may flip. Report the number of mismatches and verify each
  one is a genuine near-tie (distance difference within a small relative tolerance). Never hide mismatches.

## Benchmark methodology
- Warm-up run, then median of ≥ 3 timed runs (configurable `--reps`).
- GPU: time with `cudaEvent`, and report host→device, kernel(s), device→host and total separately.
  Exclude `cudaMalloc` and file I/O.
- CPU: time with `clock_gettime(CLOCK_MONOTONIC)` / `omp_get_wtime()`, classification only.
- Every benchmark run appends one row to a CSV in `results/` with: implementation, variant, k, n_ref, n_query,
  launch config / threads, times, accuracy, mismatches vs CPU, GPU name, CPU name, date.

## Course baseline (Colab, Tesla T4, 20k × 20k, for context only)
Naive kernel, one thread per query: best total time 341.5 ms for k = 3 (`<<<160,128>>>`) vs 20.2 s
single-thread C → 59.1× speedup; k = 60: 590.5 ms, 34.3×. Transfers were < 1 % of the total. 0 label mismatches.

## Layout (target)
```
src/        C and CUDA sources (common.h, io.c, knn_cpu.c, knn_omp.c, knn_cuda_v0.cu, v1, v2, ...)
scripts/    download_data.py, prepare_data.py
bench/      run_benchmarks.py, plot.py
tests/      tiny hand-checked cases + test runner
results/    benchmark CSVs (small, committed)
docs/img/   plots used in the README
notebooks/  original course notebook (reference only)
```

## Commands (keep this section up to date as they are created)
- `make` / `make ARCH=sm_75` / `make cpu` (CPU targets only, what CI builds) / `make test` / `make test-sklearn` / `make clean`
  (`make test`: tiny hand-checked cases in `tests/cases.py` vs CPU, OpenMP, CUDA v0 and a NumPy oracle; `tests/run_tests.py --cpu-only` skips the GPU.
  `make test-sklearn`: 20k split vs scikit-learn brute force; needs `results/labels/cpu_*.bin`)
- `build/knn_cpu --data data/20k_20k_s77 --k 3 --reps 3 --out-labels results/labels/cpu_20k_20k_s77_k3.bin`
  (appends a row to `results/benchmarks.csv`; `--no-csv` to skip, `--results PATH` to redirect)
- `build/knn_omp --data data/20k_20k_s77 --k 3 --threads 24 --chunk 16 --reps 3 --check results/labels/cpu_20k_20k_s77_k3.bin`
  (same CSV options plus `--note TEXT` for the CSV config cell; `--chunk 0` = static schedule; exits 3 on label mismatch)
- `build/knn_cuda_v0 --data data/20k_20k_s77 --k 3 --blocks 160 --threads 128 --reps 3 --check results/labels/cpu_20k_20k_s77_k3.bin`
  (same CSV/`--no-csv`/`--results`/`--out-labels` options; exits 3 if any label differs from the check file)
- `build/knn_cuda_v1 ...` same options as v0; shared-memory tiling, needs 54 features, max 640 threads/block (96 regs/thread)
- `build/knn_cuda_v2 --data data/20k_20k_s77 --k 3 --gemm own|cublas --chunk 4096 --check results/labels/cpu_20k_20k_s77_k3.bin`
  (GEMM distances + warp-per-query top-k kernel; variants `v2-own` / `v2-cublas` in the CSV; built with FMA on, so
  `--check` classifies each label mismatch as near-tie or real (`--tol`), exits 3 only on a real one; links `-lcublas`)
- `.venv/bin/python scripts/download_data.py` (once) then `.venv/bin/python scripts/prepare_data.py [--full]`
- `python bench/run_benchmarks.py --help`
  (full split: `--data data/full_s77 --results results/full.csv --sweep full|fullchunk|fullacc|fullcpu`; OpenMP writes the
  reference labels there since single-thread is ~10 min per run; results in `docs/full_dataset.md`)
