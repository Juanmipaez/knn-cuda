# knn-cuda

[![ci](https://github.com/Juanmipaez/knn-cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/Juanmipaez/knn-cuda/actions/workflows/ci.yml)

Brute-force k-nearest-neighbours classification of the [Forest Cover Type](https://archive.ics.uci.edu/dataset/31/covertype)
dataset (581,012 plots, 54 features, 7 classes) in C, OpenMP and CUDA, with an optimization ladder and benchmarks
that say what worked and what did not.

![Full dataset, k = 3: total time per implementation](docs/img/full_time.png)

On the full dataset (464,810 reference × 116,202 query plots, ≈ 54 billion distances), k = 3, on an RTX 5070 Laptop:
**1.59 s** with cuBLAS-based CUDA, against 88.7 s for 24 OpenMP threads (56×) and 610 s for one thread (384×).
Labels match the CPU reference exactly.

## Results

Everything below comes from the CSVs in [`results/`](results/): warm-up run, then the median of 3 timed runs;
GPU total = host→device + kernels + device→host (no `cudaMalloc`, no file I/O).
The tables use one fixed configuration per variant (v0/v1 `<<<160,128>>>`; v2 query chunk 4096 on 20k, 2048 on the
full split), not the best point of each sweep: the best launch config is up to ~25 % faster at k = 3 (v1 on 20k: 14.3 ms
at `<<<640,128>>>`, see `results/sweep.csv` and the launch-config heatmap).

### 20k reference × 20k query (the course setup), total time in ms

| implementation         |    k = 3 |   k = 15 |   k = 30 |   k = 60 |
|------------------------|---------:|---------:|---------:|---------:|
| CPU, 1 thread          |   4314.1 |   4373.2 |   4551.2 |   4571.3 |
| OpenMP, 24 threads     |    332.7 |    390.2 |    399.2 |    415.4 |
| CUDA v0 (naive)        |    146.6 |    140.6 |    142.4 |    152.4 |
| CUDA v1 (shared tiles) | **18.6** | **24.5** | **48.6** | **117.7** |
| CUDA v2, own SGEMM     |     23.6 |     34.7 |     61.5 |    162.2 |
| CUDA v2, cuBLAS        |     19.7 |     30.5 |     59.7 |    161.8 |

At k = 3, v1 is 232× faster than one CPU thread and 17.9× faster than 24 OpenMP threads. At k = 60 the margin
over OpenMP shrinks to 3.5×. The v0 → v1 → v2 comparison in one plot:

![CUDA variants, 20k x 20k](docs/img/gpu_variants.png)

### Full dataset, total time in s

| implementation         | k = 3 | k = 15 | k = 30 | k = 60 |
|------------------------|------:|-------:|-------:|-------:|
| CPU, 1 thread          | 610.3 |      – |      – |      – |
| OpenMP, 24 threads     | 88.73 |  95.49 |  97.74 |  90.79 |
| CUDA v0                | 16.82 |  17.01 |  16.94 |  16.56 |
| CUDA v1                |  1.94 |   2.02 |   2.10 |   3.04 |
| CUDA v2, own SGEMM     |  2.47 |   2.73 |   3.77 |   8.50 |
| CUDA v2, cuBLAS        |  1.59 |   1.86 |   2.85 |   7.64 |

Which GPU variant wins depends on k: cuBLAS v2 for small k, v1 from about k = 30 up. Details, the chunk-size sweep and
the accuracy-vs-k plot are in [`docs/full_dataset.md`](docs/full_dataset.md).
Accuracy on the full split is 93.43 % at k = 3 (best: 93.66 % at k = 1); with only 20,000 reference plots it is 79.66 %.

### Correctness

- v0 and v1 are bit-identical to the single-thread reference (`-fmad=false` on the GPU, `-ffp-contract=off` on the CPU).
- v2 uses a different formula and rounding, so a near-tie could flip a label. `--check` re-examines every flipped
  query in double precision and classifies it as a genuine near-tie or a real error. In all runs listed above there were
  **0 mismatches**, so that path has not fired on real data yet.
- `make test` checks tiny hand-made cases (ties, k = 1, k = n_ref, duplicate points) against a NumPy oracle;
  `make test-sklearn` cross-checks the 20k split against scikit-learn's brute force.

## What I optimized and why

1. **CPU reference and OpenMP.** One straightforward single-thread implementation defines the algorithm; the OpenMP
   version parallelizes the query loop and keeps the float operation order, so labels stay identical. 24 threads give
   14.4× on 20k × 20k in the thread-scaling run (13.0× in the table above, a separate run), with a knee at 8 threads. The baseline is the same algorithm on all cores, not hand-vectorized CPU
   code, so it understates what a tuned CPU could do ([`docs/openmp.md`](docs/openmp.md)).
2. **v0, naive CUDA.** One thread per query, everything in global memory. 29× over one CPU thread, and nearly
   independent of k ([`docs/results_v0.md`](docs/results_v0.md)).
3. **v1, shared-memory tiling.** The reference set is streamed through shared memory so each reference point is read
   from global memory once per block instead of once per thread, and the query row lives in registers.
   This is the biggest single step: 7.9× over v0 at k = 3 (146.6 → 18.6 ms).
4. **v2, distances as a matrix product.** ‖q − r‖² = ‖q‖² + ‖r‖² − 2·q·r turns the distance computation into a GEMM,
   done with my own tiled SGEMM and with cuBLAS, followed by a warp-per-query top-k kernel. Queries go through in chunks
   so the distance block fits in VRAM. It wins on the full dataset at small k, but on 20k × 20k it never beat v1, and at
   large k the top-k kernel dominates and v2 loses clearly. The GEMM formulation is not automatically better here. My guess is that with only 54 features the matrix product has
   little arithmetic to amortize and the top-k selection is the cost, but that is a reading of the timings, not a profile
   (Nsight Compute is not installed on this machine).

## Reproduce

Needs `gcc`, OpenMP, CUDA ≥ 12.8 for `sm_120` (any CUDA that knows your GPU otherwise), Python 3.

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_data.py                 # Forest Cover Type -> data/raw/
.venv/bin/python scripts/prepare_data.py                  # 20k x 20k split, seed 77 -> data/20k_20k_s77
.venv/bin/python scripts/prepare_data.py --full           # 80/20 split -> data/full_s77 (optional)

make                                                      # ARCH=sm_75 for a Colab T4; CCBIN=... if nvcc rejects your gcc
make test

build/knn_cpu     --data data/20k_20k_s77 --k 3 --reps 3 --out-labels results/labels/cpu_20k_20k_s77_k3.bin
build/knn_omp     --data data/20k_20k_s77 --k 3 --threads 24 --check results/labels/cpu_20k_20k_s77_k3.bin
build/knn_cuda_v1 --data data/20k_20k_s77 --k 3 --check results/labels/cpu_20k_20k_s77_k3.bin
build/knn_cuda_v2 --data data/20k_20k_s77 --k 3 --gemm cublas --check results/labels/cpu_20k_20k_s77_k3.bin

python bench/run_benchmarks.py --help                     # the sweeps behind the tables
python bench/plot.py                                      # regenerates docs/img/*.png from results/*.csv
```

Algorithm spec: squared Euclidean distance over the 54 z-scored features (reference-set mean and std, no square root),
majority vote among the k nearest, ties go to the smallest label. Data format: [`docs/data_format.md`](docs/data_format.md).

## Hardware and caveats

- GPU: NVIDIA GeForce RTX 5070 Laptop (Blackwell, `sm_120`), 8 GB. CPU: Intel Core Ultra 9 275HX (8 P + 16 E cores, 24 threads).
  OS: CachyOS.
- **This laptop throttles.** A first pass of the GPU benchmarks right after long CPU runs came out up to 4× slower than a
  rerun on the idle machine, so the published numbers were re-measured idle. Expect timings to vary with thermals.
- The 20k results are single machine, 3 timed runs per point; differences of a few percent are noise.
- Course baseline for context (not re-measured): on a Colab T4 the naive kernel took 341.5 ms at k = 3 against 20.2 s for
  single-thread C (59×). The same kernel is 2.4× faster on the 5070, but its speedup over this machine's own CPU is
  smaller (about 30×), because this CPU is 4.7× faster than the Colab one. Speedups only compare against the CPU of the same machine.

## Credits and license

Started as a course project (Computación Paralela, UNAL, 2026-2) with Rusbel Jaramillo and Juan Camilo Marín; the
original notebook is kept in [`notebooks/`](notebooks/) for reference. This repository is Juanmi's independent rewrite and extension; no code was copied from the course notebook. I built it with Claude Code as a coding assistant: I wrote the plan and specification (CLAUDE.md, ROADMAP.md), set the correctness and benchmarking rules, and reviewed, tested and committed every change.

Dataset: Blackard, J. (1998), *Covertype*, UCI Machine Learning Repository.

MIT licensed, see [`LICENSE`](LICENSE).
