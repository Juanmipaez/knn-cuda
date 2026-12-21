# Full dataset (M9)

Split `data/full_s77`: 464,810 reference × 116,202 query plots (80/20 shuffled split, seed 77),
54 features, ≈ 54 billion distances per classification. RTX 5070 Laptop, Core Ultra 9 275HX.
All numbers come from `results/full.csv` (`bench/run_benchmarks.py --sweep full|fullchunk|fullacc|fullcpu`,
warm-up + median of 3 timed runs, total = h2d + kernels + d2h).

## Total time (s)

| implementation        | k = 3 | k = 15 | k = 30 | k = 60 |
|-----------------------|------:|-------:|-------:|-------:|
| CPU, 1 thread         | 610.3 |      – |      – |      – |
| OpenMP, 24 threads    | 88.73 |  95.49 |  97.74 |  90.79 |
| CUDA v0 (160×128)     | 16.82 |  17.01 |  16.94 |  16.56 |
| CUDA v1 (160×128)     |  1.94 |   2.02 |   2.10 |   3.04 |
| CUDA v2, own SGEMM    |  2.47 |   2.73 |   3.77 |   8.50 |
| CUDA v2, cuBLAS       |  1.59 |   1.86 |   2.85 |   7.64 |

- Best GPU variant vs 1 thread (k = 3): 610.3 / 1.59 = **384×**. Best GPU vs 24-thread OpenMP: 88.73 / 1.59 = **56×** at
  k = 3, 90.79 / 3.04 = **30×** at k = 60.
- cuBLAS v2 wins for small k; v1 wins from about k = 30 on (the warp-per-query top-k kernel gets expensive as k grows).
  Beyond k ≈ 90 v2 slows down sharply (k = 151: 61 s, `results/full.csv`), so v1 is the one to use for large k.
- The single-thread CPU was only run at k = 3 (about 10 minutes per run); its time hardly depends on k on the 20k split.

## Correctness

- No single-thread labels exist for k = 15, 30, 60 (too slow), so the OpenMP labels are the reference there.
  OpenMP is identical to the CPU reference on the 20k split, and the single-thread and OpenMP labels at k = 3 on the full
  split are byte-identical (`cmp`).
- v0, v1, v2-own and v2-cublas: **0 label mismatches** against that reference at k = 3, 15, 30, 60 (column `mismatches`),
  so the near-tie analysis never had to fire.
- The other k values in the accuracy plot have no reference labels and were run without `--check`.

## Accuracy vs k (`docs/img/full_accuracy_vs_k.png`)

Best accuracy is k = 1 (93.66 %); k = 3 gives 93.43 %. Accuracy falls steadily with k (k = 60: 86.30 %, k = 151: 82.54 %).
With only 20,000 reference plots k = 3 gave 79.66 %: the extra reference data is worth about 14 points.

## v2 chunk size (k = 3)

Total time in s, chunk = queries per GEMM block (block = chunk × 464,810 floats):

| chunk | 256 | 512 | 1024 | 2048 | 4096 |
|-------|----:|----:|-----:|-----:|-----:|
| own SGEMM | 3.88 | 2.86 | 2.40 | 2.47 | 2.36 |
| cuBLAS    | 3.66 | 2.03 | 1.51 | 1.59 | 1.46 |

2048 (3.8 GB block) is the default of the sweeps: 4096 is a few percent faster but needs 7.6 GB of the 8 GB of VRAM.

## Measurement note: this laptop throttles

A first pass of the GPU points (right after long OpenMP runs) came out 1.3–4× slower than a rerun on the idle machine
(for example v2-own k = 3 at chunk 1024: 9.6 s vs 2.4 s); the large-k points, which are compute-bound, did not change.
The first pass was discarded and all GPU points were re-measured with the machine otherwise idle; OpenMP was re-measured
too (88.7–97.7 s against 98–110 s in the first pass). Expect timings to vary with the thermal state.
