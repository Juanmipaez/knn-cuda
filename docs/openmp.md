# OpenMP baseline (M5)

`src/knn_omp.c` is the single-thread reference with the query loop parallelised:
one `#pragma omp for` over queries, per-thread top-k scratch arrays, each thread writes its own
slice of the output. Same distance loop, same float operation order, same tie rules, so the
labels are identical to `knn_cpu` (0 mismatches in every run below; `--check` enforces it).

Build flags: `-O3 -march=native -fopenmp -ffp-contract=off`. One thread of `knn_omp` takes
4320.7 ms against 4314.6 ms for `knn_cpu`, so `-march=native` buys nothing here: the 54-term
distance sum has to be added in index order to stay bit-identical to the GPU, and the compiler
may not reorder float additions to vectorize it. A hand-vectorized CPU kernel would be faster;
this baseline is "the same algorithm on all cores", not "the best possible CPU code".

Schedule: `dynamic` with chunks of 16 queries (`--chunk`, 0 = static). Hardware: Core Ultra 9
275HX, 8 P-cores + 16 E-cores, 24 threads (no SMT). All numbers: 20k × 20k split (`20k_20k_s77`),
median of 3 timed runs after a warm-up, from `results/benchmarks.csv` and `results/omp_pinning.csv`.

## Thread scaling, k = 3

| threads | time (ms) | speedup vs 1 thread | efficiency |
|---:|---:|---:|---:|
| 1 | 4320.7 | 1.00× | 100 % |
| 2 | 2328.7 | 1.86× | 93 % |
| 4 | 1285.5 | 3.36× | 84 % |
| 6 | 827.4 | 5.22× | 87 % |
| 8 | 643.2 | 6.72× | 84 % |
| 9 | 604.8 | 7.14× | 79 % |
| 10 | 579.3 | 7.46× | 75 % |
| 12 | 522.3 | 8.27× | 69 % |
| 16 | 428.0 | 10.10× | 63 % |
| 20 | 341.9 | 12.64× | 63 % |
| 24 | 300.5 | 14.38× | 60 % |

(All 24 points are in `results/benchmarks.csv`.)

The knee is at 8 threads, as expected: up to 8 each added thread buys ~0.8 of a thread
(6.72× at 8), from 8 to 24 each one buys ~0.5 (14.38× at 24). The curve bends but does not flatten,
so using all 24 threads is still the fastest setting for every k tried.

### What the pinned runs show (`results/omp_pinning.csv`)

I pinned threads with `taskset` to separate "P-cores vs E-cores" from everything else
(CPUs 0–7 are taken to be the P-cores: a single thread on CPU 0 is 14 % faster than on CPUs 8 or 23).

| run | time (ms) |
|---|---:|
| 1 thread on CPU 0 (P) | 4330.4 |
| 1 thread on CPU 8 (E) | 5031.8 |
| 1 thread on CPU 23 (E) | 5033.1 |
| 8 threads on CPUs 0–7 (P only) | 633.5 |
| 8 threads on CPUs 8–15 (E only) | 629.9 |
| 4 threads on CPUs 8–11 (E only) | 1300.2 |
| 16 threads on CPUs 8–23 (E only) | 378.3 |
| 24 threads on CPUs 0–23 (all) | 296.9 |

Two things worth knowing:

1. **An E-core is not much slower than a P-core on this loop** (+16 % solo), and 8 E-cores together match
   8 P-cores. The knee is therefore not "E-cores are slow". The unpinned 8-thread run (643.2 ms) is
   as fast as the P-only pinned one, so the OS already fills the P-cores first.
2. **The two groups do not add up.** Run separately, P×8 takes 633.5 ms and E×16 takes 378.3 ms; if
   they could run concurrently without disturbing each other the combined time would be
   1 / (1/633.5 + 1/378.3) ≈ 237 ms. Measured with all 24 threads: 296.9 ms, about 80 % of that.
   The probable cause is shared limits on a laptop part under all-core load (package power and
   clocks, shared L3 and memory bandwidth), but I did not log frequencies or counters, so this is
   an inference, not a measurement.

Static vs dynamic scheduling (k = 3): static gives 710.7 / 503.4 / 346.3 ms at 8 / 16 / 24 threads against
643.2 / 428.0 / 300.5 ms for dynamic:16, so dynamic is 10–18 % faster. Threads run at different speeds (P vs E,
clock changes), and a static split makes everyone wait for the slowest.

## GPU speedups against both CPU baselines

CUDA v0 (naive, `<<<160,128>>>`, total = h2d + kernel + d2h) on the RTX 5070 Laptop, from `results/benchmarks.csv`:

| k | 1 thread (ms) | best OpenMP (ms), 24 threads | CUDA v0 total (ms) | v0 vs 1 thread | v0 vs best OpenMP |
|---:|---:|---:|---:|---:|---:|
| 3 | 4314.6 | 300.5 | 139.7 | 30.9× | 2.15× |
| 15 | 4365.2 | 304.2 | 160.6 | 27.2× | 1.89× |
| 30 | 4432.1 | 320.3 | 145.4 | 30.5× | 2.20× |
| 60 | 4957.5 | 325.2 | 158.4 | 31.3× | 2.05× |

Against one thread the naive kernel looks like a 27–31× win; against all 24 cores it is a 1.9–2.2× win.
The course's 59× (Colab T4 vs a Colab single-thread CPU that needed 20.2 s) was partly a slow baseline:
this machine's single thread does the same job in 4.3 s. This is the number the later kernels (v1, v2)
have to beat.
