# knn-cuda — roadmap

One milestone ≈ one to three commits, all made by Juanmi. Tick boxes as you go.
Each milestone ends with: summary of changes + proposed commit message(s), then stop.

---

## M0 — Toolchain and repo skeleton
- [x] Check toolchain: `nvidia-smi`, `nvcc --version` (≥ 12.8 for sm_120), `gcc --version`, OpenMP works,
      and a 10-line CUDA "hello" kernel compiles with `-arch=sm_120` and runs.
- [x] `.gitignore` (data/, *.bin, build/, __pycache__, .venv/, large outputs).
- [x] Move the course notebook to `notebooks/course_original.ipynb`.
- [x] Folder skeleton from CLAUDE.md, a `Makefile` with `ARCH ?= sm_120`, and a Python venv
      (`requirements.txt`: numpy, pandas, matplotlib, scikit-learn, kagglehub).
- [x] README stub: one-line description, "work in progress", credits line for the course team.

**Done when:** `make` builds an empty target cleanly, and the hello kernel ran on the 5070.

## M1 — Data pipeline
- [x] `scripts/download_data.py`: get covtype (UCI direct download if it works without an account, else kagglehub) → `data/raw/`.
- [x] `scripts/prepare_data.py --n-ref 20000 --n-query 20000 --seed 77` and `--full` (80/20 split).
      Normalization per the spec. Writes float32 features + int32 labels (reference **and** query) to `data/<name>/`
      plus a small `meta.json` (sizes, seed, feature count, means/stds).
- [x] Document the binary format in `docs/data_format.md`.

**Done when:** sizes are verified by the script, and the 20k/20k split reproduces the course split (same seed and sampling).

## M2 — Sequential C reference
- [x] `src/io.c` + `common.h`: load a split from `data/<name>/`.
- [x] `src/knn_cpu.c`: insertion-based top-k, majority vote, tie rule. CLI: `--data`, `--k`, `--reps`, `--out-labels`.
- [x] Prints time and accuracy, and appends a CSV row to `results/`.

**Done when:** accuracy is printed for k = 3, 15, 30, 60 and the labels are saved for later comparison.

## M3 — CUDA v0 (naive, port of the course idea)
- [x] `src/knn_cuda_v0.cu`: one thread per query (grid-stride loop instead of manual chunking), everything in global memory.
- [x] CLI: `--k --blocks --threads --reps --check <cpu_labels>`. cudaEvent timing split into h2d / kernel / d2h.
- [x] Error-checking macro for every CUDA call.

**Done when:** 0 mismatches vs CPU for all four k values, and the first 5070 vs T4 comparison is written down.

## M4 — Tests and accuracy checks
- [x] `tests/`: tiny hand-made datasets with known answers (ties, k = 1, k = n_ref, duplicate points).
- [x] `make test` runs CPU and GPU on them and compares.
- [x] `tests/check_sklearn.py`: cross-check neighbours/accuracy with scikit-learn's brute-force KNN on the 20k split
      (note that sklearn's tie-breaking differs; compare neighbour sets, not only labels).

## M5 — Fair CPU baseline: OpenMP
- [x] `src/knn_omp.c`, compiled with `-O3 -march=native -fopenmp`, `--threads`.
- [x] Thread-scaling run 1 → 24. Expect a knee around 8 (performance cores). Explain it in the notes.

**Done when:** GPU speedups are reported against both 1 thread and the best OpenMP time.

## M6 — Benchmark harness and plots
- [x] `bench/run_benchmarks.py`: runs the sweep (implementations × k × configs), with resume support, writes `results/*.csv`.
- [x] `bench/plot.py`: time vs k, speedup bars, thread scaling, launch-config heatmap → `docs/img/*.png`.

## M7 — CUDA v1: shared-memory tiling
- [x] Reference points loaded cooperatively into shared memory in tiles; each thread still owns a query.
- [x] Check coalescing (consider a feature-major layout); compare block sizes. (Tile load is one contiguous slab, so no transpose needed; block sizes swept in `results/sweep.csv`.)
- [ ] Optional (`ncu` not installed here): profile v0 vs v1 with Nsight Compute (`ncu`) and note memory throughput.

**Done when:** v1 matches the CPU exactly, and its speedup over v0 is measured and explained.

## M8 — CUDA v2: distances as a matrix product + top-k kernel
- [x] ‖q − r‖² = ‖q‖² + ‖r‖² − 2·q·r. Compute the Q·Rᵀ block with (a) your own tiled SGEMM kernel, then (b) cuBLAS.
- [x] Separate top-k selection kernel (one warp or block per query).
- [x] Process the query set in chunks so the distance block fits in VRAM.
- [x] Mismatch analysis per the correctness policy. (`--check` re-examines every flipped query in double precision; on the 20k split there were 0 flips at k = 3/15/30/60, so that path has not fired on real data yet.)

**Done when:** v0 → v1 → v2 (own) → v2 (cuBLAS) timings are in one table and one plot.

## M9 — Full dataset
- [x] `--full` split (~465k reference × ~116k query ≈ 54 billion distances). Chunking is mandatory
      (the full distance matrix would be ~200 GB). (v2 chunks the queries; v0/v1 need no distance matrix. Results in `docs/full_dataset.md`.)
- [x] Accuracy vs k plot on the full data. Time for the best GPU variant vs best OpenMP (CPU only if feasible, else extrapolate clearly labelled). (Single-thread CPU was feasible: measured at k = 3, 610 s.)

## M10 — Polish and publish
- [x] README: hero plot, results table, "what I optimized and why", how to reproduce, hardware, credits, license (MIT).
- [x] GitHub Actions: build the CPU targets + run tests (CUDA: compile-only in an nvidia/cuda container if simple). (`.github/workflows/ci.yml`; the CPU job's steps pass locally, the workflow itself has not run on GitHub yet.)
- [ ] Repo description and topics (cuda, knn, gpu, openmp, hpc). Pin it.
- [ ] Project page on juanmi-site (`/projects/knn-cuda`) with a short write-up.

---

### Ideas parking lot (not planned)
- Half-precision / tensor-core GEMM and its effect on accuracy.
- Comparison with FAISS-GPU.
- Feature-binarization trick for the 44 one-hot columns.
