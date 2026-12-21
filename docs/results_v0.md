# CUDA v0 (naive) — first results

`src/knn_cuda_v0.cu`: one thread per query (grid-stride loop), every array in global memory.
Data: `20k_20k_s77` (20,000 reference × 20,000 query, 54 features). Launch config `<<<160,128>>>`
(the course setup). Median of 3 timed runs after one warm-up. Raw rows: `results/benchmarks.csv`.

## RTX 5070 Laptop vs the single-thread C reference (same machine)

| k  | CPU 1 thread (ms) | v0 total (ms) | v0 kernel (ms) | h2d (ms) | d2h (ms) | speedup | accuracy | mismatches vs CPU |
|----|------------------:|--------------:|---------------:|---------:|---------:|--------:|---------:|------------------:|
| 3  | 4314.6 | 139.7 | 138.4 | 1.04 | 0.031 | 30.9× | 0.7966 | 0 |
| 15 | 4365.2 | 160.6 | 159.4 | 1.14 | 0.033 | 27.2× | 0.7667 | 0 |
| 30 | 4432.1 | 145.4 | 144.2 | 1.17 | 0.030 | 30.5× | 0.7410 | 0 |
| 60 | 4957.5 | 158.4 | 157.2 | 1.16 | 0.032 | 31.3× | 0.7121 | 0 |

Speedup = CPU time / v0 total time (transfers included). Labels are bit-identical to the CPU
reference for all four k (`-fmad=false` on the GPU, `-ffp-contract=off` on the CPU).

## 5070 vs the Colab T4 course baseline

The T4 numbers come from the course notebook (not re-measured here):

| k  | T4 total (ms) | 5070 v0 total (ms) | 5070 / T4 |
|----|--------------:|-------------------:|----------:|
| 3  | 341.5 | 139.7 | 2.44× faster |
| 60 | 590.5 | 158.4 | 3.73× faster |

Reading it:

- **The GPU got 2.4–3.7× faster, but the headline speedup got smaller (59× → 31× at k = 3).**
  The course baseline divided by a 20.2 s Colab CPU; this laptop's CPU needs 4.3 s for the same
  work (4.7× faster than the Colab CPU), so the denominator shrank more than the numerator.
  Speedups are only comparable against the CPU of the same machine.
- **Transfers are under 1 % of the total**, same as in the course (≈ 1.2 ms of 140–160 ms).
- **k barely matters on the 5070** (k = 60 costs ≈ 13 % more than k = 3), while on the T4 it was +73 %.
  The times are not monotonic in k (k = 15 is slower than k = 30); with 3 reps per row this is most likely
  noise, but it was not investigated.
- **Likely headroom, not yet measured.** 160 blocks of 128 threads is only ≈ 20k threads,
  roughly one query per thread, and every thread re-reads its query from global memory on each
  reference point. These are what M6 (launch-config sweep) and M7 (shared-memory tiling) address;
  no claim is made here about the cause until they are measured.
