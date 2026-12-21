/* knn_cuda_v1.cu — CUDA kNN v1: v0 + shared-memory tiling of the reference set.
 *
 * Still one thread per query and a per-thread top-k list in global memory; the
 * reference points are staged through shared memory tile by tile (see the kernel
 * comment). The arithmetic mirrors knn_cpu.c operation by operation, so with
 * -fmad=false the labels must be identical to the CPU reference.
 */
#include "common.h"
#include "cuda_util.cuh"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The top-k list of thread `tid` lives in global memory, interleaved by thread (as in v0).
 *
 * What changes vs v0:
 *   - the reference set is streamed through shared memory in tiles of TILE points.
 *     The whole block loads a tile with fully coalesced reads (the tile is one
 *     contiguous slab of the row-major ref_x), then every thread scans it. All
 *     threads of a warp read the same shared address at the same time = broadcast,
 *     no bank conflicts. Each reference point is now read from global memory once
 *     per BLOCK instead of once per THREAD.
 *   - the query row is kept in registers (NF is a compile-time constant), so it is
 *     read from global memory once instead of once per reference point.
 * Arithmetic, feature order and the insertion are unchanged -> identical labels. */
#define NF 54
#define TILE 128

__global__ void knn_v1_kernel(const float *__restrict__ ref_x, const int *__restrict__ ref_y,
                              const float *__restrict__ query_x, int n_ref, int n_query,
                              int k, float *best_d, int *best_y, int *pred) {
    __shared__ float s_x[TILE * NF];
    __shared__ int s_y[TILE];

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    /* The loop bound is uniform across the block (base depends only on blockIdx),
     * so every thread reaches every __syncthreads(). */
    for (int base = blockIdx.x * blockDim.x; base < n_query; base += stride) {
        const int qi = base + threadIdx.x;
        const bool active = qi < n_query;

        float q[NF];
        if (active) {
#pragma unroll
            for (int f = 0; f < NF; f++) q[f] = query_x[(size_t)qi * NF + f];
        }
        int filled = 0;

        for (int t0 = 0; t0 < n_ref; t0 += TILE) {
            const int cnt = min(TILE, n_ref - t0);
            __syncthreads(); /* previous tile fully consumed */
            for (int i = threadIdx.x; i < cnt * NF; i += blockDim.x)
                s_x[i] = ref_x[(size_t)t0 * NF + i];
            for (int i = threadIdx.x; i < cnt; i += blockDim.x) s_y[i] = ref_y[t0 + i];
            __syncthreads();

            if (!active) continue;
            for (int j = 0; j < cnt; j++) {
                const float *p = s_x + j * NF;
                float d = 0.0f;
#pragma unroll
                for (int f = 0; f < NF; f++) {
                    float diff = q[f] - p[f];
                    d += diff * diff;
                }

                int pos;
                if (filled < k) {
                    pos = filled++;
                } else if (d < best_d[(size_t)(k - 1) * stride + tid]) {
                    pos = k - 1;
                } else {
                    continue;
                }
                while (pos > 0 && best_d[(size_t)(pos - 1) * stride + tid] > d) {
                    best_d[(size_t)pos * stride + tid] = best_d[(size_t)(pos - 1) * stride + tid];
                    best_y[(size_t)pos * stride + tid] = best_y[(size_t)(pos - 1) * stride + tid];
                    pos--;
                }
                best_d[(size_t)pos * stride + tid] = d;
                best_y[(size_t)pos * stride + tid] = s_y[j];
            }
        }

        if (active) {
            int votes[MAX_LABELS] = {0};
            for (int j = 0; j < k; j++) votes[best_y[(size_t)j * stride + tid]]++;
            int best = 0;
            for (int c = 1; c < MAX_LABELS; c++)
                if (votes[c] > votes[best]) best = c; /* strict: smallest label wins ties */
            pred[qi] = best;
        }
        __syncthreads(); /* before the next round overwrites the tile */
    }
}

static double accuracy(const int *pred, const int *truth, int n) {
    int hit = 0;
    for (int i = 0; i < n; i++) hit += pred[i] == truth[i];
    return (double)hit / n;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [--data DIR] [--k K] [--blocks B] [--threads T] [--reps N]\n"
            "          [--check CPU_LABELS] [--out-labels FILE] [--results CSV] [--no-csv]\n"
            "  --data DIR         split folder (default data/20k_20k_s77)\n"
            "  --k K              neighbours (default 3)\n"
            "  --blocks B         grid size (default 160, the course setup)\n"
            "  --threads T        block size (default 128)\n"
            "  --reps N           timed runs after one warm-up; medians are reported (default 3)\n"
            "  --check FILE       labels from knn_cpu for the same data and k; counts mismatches\n"
            "  --out-labels FILE  save the predicted labels (int32, one per query)\n"
            "  --results CSV      append one row here (default results/benchmarks.csv)\n"
            "  --no-csv           do not write a CSV row\n",
            prog);
}

int main(int argc, char **argv) {
    const char *data = "data/20k_20k_s77";
    const char *check = NULL, *out_labels = NULL;
    const char *csv = "results/benchmarks.csv";
    int k = 3, blocks = 160, threads = 128, reps = 3, write_csv = 1;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int has_val = i + 1 < argc;
        if (!strcmp(a, "--data") && has_val) data = argv[++i];
        else if (!strcmp(a, "--k") && has_val) k = atoi(argv[++i]);
        else if (!strcmp(a, "--blocks") && has_val) blocks = atoi(argv[++i]);
        else if (!strcmp(a, "--threads") && has_val) threads = atoi(argv[++i]);
        else if (!strcmp(a, "--reps") && has_val) reps = atoi(argv[++i]);
        else if (!strcmp(a, "--check") && has_val) check = argv[++i];
        else if (!strcmp(a, "--out-labels") && has_val) out_labels = argv[++i];
        else if (!strcmp(a, "--results") && has_val) csv = argv[++i];
        else if (!strcmp(a, "--no-csv")) write_csv = 0;
        else { usage(argv[0]); return 2; }
    }

    Split s;
    if (split_load(data, &s)) return 1;
    if (k < 1 || k > s.n_ref || reps < 1 || blocks < 1 || threads < 1 || threads > 1024) {
        fprintf(stderr, "need 1 <= k <= n_ref (%d), reps >= 1, blocks >= 1, 1 <= threads <= 1024\n", s.n_ref);
        return 2;
    }

    int *cpu_pred = NULL, n_cpu = 0;
    if (check) {
        if (labels_load(check, &cpu_pred, &n_cpu)) return 1;
        if (n_cpu != s.n_query) {
            fprintf(stderr, "%s has %d labels, the split has %d queries\n", check, n_cpu, s.n_query);
            return 2;
        }
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    char gpu[256];
    snprintf(gpu, sizeof gpu, "%s", prop.name);
    for (char *c = gpu; *c; c++) if (*c == ',') *c = ' ';

    if (s.n_features != NF) {
        fprintf(stderr, "v1 is compiled for %d features, the split has %d\n", NF, s.n_features);
        return 2;
    }
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, knn_v1_kernel));
    if (threads > attr.maxThreadsPerBlock) {
        fprintf(stderr, "v1 uses %d registers per thread, so at most %d threads per block (asked for %d)\n",
                attr.numRegs, attr.maxThreadsPerBlock, threads);
        return 2;
    }
    const size_t nf = (size_t)s.n_features;
    const size_t ref_bytes = (size_t)s.n_ref * nf * sizeof(float);
    const size_t query_bytes = (size_t)s.n_query * nf * sizeof(float);
    const size_t stride = (size_t)blocks * threads;

    /* Allocation is outside the timed region (and so is file I/O). */
    float *d_ref_x, *d_query_x, *d_best_d;
    int *d_ref_y, *d_best_y, *d_pred;
    CUDA_CHECK(cudaMalloc(&d_ref_x, ref_bytes));
    CUDA_CHECK(cudaMalloc(&d_ref_y, (size_t)s.n_ref * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_query_x, query_bytes));
    CUDA_CHECK(cudaMalloc(&d_best_d, stride * (size_t)k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_best_y, stride * (size_t)k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pred, (size_t)s.n_query * sizeof(int)));

    int *pred = (int *)malloc((size_t)s.n_query * sizeof *pred);
    double *t_h2d = (double *)malloc((size_t)reps * sizeof(double));
    double *t_ker = (double *)malloc((size_t)reps * sizeof(double));
    double *t_d2h = (double *)malloc((size_t)reps * sizeof(double));
    double *t_tot = (double *)malloc((size_t)reps * sizeof(double));

    cudaEvent_t e[4];
    for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventCreate(&e[i]));

    for (int r = -1; r < reps; r++) { /* r = -1 is the warm-up */
        CUDA_CHECK(cudaEventRecord(e[0]));
        CUDA_CHECK(cudaMemcpy(d_ref_x, s.ref_x, ref_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ref_y, s.ref_y, (size_t)s.n_ref * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_query_x, s.query_x, query_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e[1]));
        knn_v1_kernel<<<blocks, threads>>>(d_ref_x, d_ref_y, d_query_x, s.n_ref, s.n_query,
                                           k, d_best_d, d_best_y, d_pred);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaEventRecord(e[2]));
        CUDA_CHECK(cudaMemcpy(pred, d_pred, (size_t)s.n_query * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(e[3]));
        CUDA_CHECK(cudaEventSynchronize(e[3]));

        if (r < 0) continue;
        float a, b, c, t;
        CUDA_CHECK(cudaEventElapsedTime(&a, e[0], e[1]));
        CUDA_CHECK(cudaEventElapsedTime(&b, e[1], e[2]));
        CUDA_CHECK(cudaEventElapsedTime(&c, e[2], e[3]));
        CUDA_CHECK(cudaEventElapsedTime(&t, e[0], e[3]));
        t_h2d[r] = a; t_ker[r] = b; t_d2h[r] = c; t_tot[r] = t;
    }

    double h2d = median(t_h2d, reps), ker = median(t_ker, reps);
    double d2h = median(t_d2h, reps), tot = median(t_tot, reps);
    double acc = accuracy(pred, s.query_y, s.n_query);

    long mismatches = -1;
    if (check) {
        mismatches = 0;
        for (int i = 0; i < s.n_query; i++) mismatches += pred[i] != cpu_pred[i];
    }

    char cfg[64];
    snprintf(cfg, sizeof cfg, "%dx%d", blocks, threads); /* blocks x threads; no comma, keeps the CSV valid */

    printf("cuda v1  k=%-3d  n_ref=%d n_query=%d  <<<%d,%d>>>  %s\n", k, s.n_ref, s.n_query, blocks, threads, gpu);
    printf("  h2d=%.3f ms  kernel=%.3f ms  d2h=%.3f ms  total=%.3f ms (median of %d)\n", h2d, ker, d2h, tot, reps);
    printf("  accuracy=%.4f", acc);
    if (check) printf("  mismatches vs CPU=%ld", mismatches);
    printf("\n");

    int rc = (check && mismatches != 0) ? 3 : 0; /* nonzero exit if the labels differ */
    if (out_labels && labels_save(out_labels, pred, s.n_query)) rc = 1;
    if (write_csv) {
        char cpu[128], dataset[128];
        cpu_name(cpu, sizeof cpu);
        path_basename(data, dataset, sizeof dataset);
        ResultRow row;
        memset(&row, 0, sizeof row);
        row.impl = "cuda"; row.variant = "v1"; row.dataset = dataset;
        row.k = k; row.n_ref = s.n_ref; row.n_query = s.n_query; row.config = cfg;
        row.h2d_ms = h2d; row.kernel_ms = ker; row.d2h_ms = d2h; row.total_ms = tot;
        row.accuracy = acc; row.mismatches = mismatches; row.gpu = gpu; row.cpu = cpu;
        if (results_append(csv, &row)) rc = 1;
    }

    for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventDestroy(e[i]));
    CUDA_CHECK(cudaFree(d_ref_x)); CUDA_CHECK(cudaFree(d_ref_y)); CUDA_CHECK(cudaFree(d_query_x));
    CUDA_CHECK(cudaFree(d_best_d)); CUDA_CHECK(cudaFree(d_best_y)); CUDA_CHECK(cudaFree(d_pred));
    free(pred); free(cpu_pred); free(t_h2d); free(t_ker); free(t_d2h); free(t_tot);
    split_free(&s);
    return rc;
}
