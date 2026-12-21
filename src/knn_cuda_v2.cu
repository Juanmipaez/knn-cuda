/* knn_cuda_v2.cu — CUDA kNN v2: distances as a matrix product + a separate top-k kernel.
 *
 *   ||q - r||^2 = ||q||^2 + ||r||^2 - 2 q.r
 *
 * For a chunk of queries Q (m x 54) the product -2 * Q * R^T (m x n_ref) is computed
 * by a GEMM, either our own tiled SGEMM (--gemm own) or cuBLAS (--gemm cublas).
 * A second kernel, one warp per query, adds the norms and keeps the k smallest.
 * The queries go through in chunks so the m x n_ref block fits in VRAM.
 *
 * Unlike v0/v1 the rounding differs from the CPU reference (different summation
 * order, cancellation in the norm formula, FMA), so a near-tie can flip a label.
 * With --check every mismatch is re-examined in double precision and classified:
 * a genuine near-tie (the neighbour sets differ only by points whose true distance
 * is within a small tolerance of the k-th distance) or a real error.
 */
#include "common.h"
#include "cuda_util.cuh"

#include <cublas_v2.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF_MAX 4096 /* just a sanity bound on --features */
#define WARPS 2     /* queries (warps) per top-k block */

#define CUBLAS_CHECK(call)                                                        \
    do {                                                                          \
        cublasStatus_t st_ = (call);                                              \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                       \
            fprintf(stderr, "cuBLAS error at %s:%d: status %d (%s)\n", __FILE__,  \
                    __LINE__, (int)st_, #call);                                   \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

/* ---- squared norm of every row: one thread per row ---------------------------------- */
__global__ void row_norms(const float *__restrict__ x, int rows, int nf, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float s = 0.0f;
    for (int f = 0; f < nf; f++) {
        float v = x[(size_t)i * nf + f];
        s += v * v;
    }
    out[i] = s;
}

/* ---- own SGEMM: C[m][n] = alpha * sum_k A[m][k] * B[n][k]  (A: M x K, B: N x K, both row-major) ----
 * 64x64 output tile per block, 16x16 threads, each owns a 4x4 register tile, K walked in
 * steps of BK. A and B tiles are staged in shared memory transposed ([k][row]) so the inner
 * loop reads A as a broadcast and B as 16 consecutive floats. Output columns are tx + 16*j,
 * so a warp writes 16 consecutive floats per row (coalesced). K need not be a multiple of BK
 * (out-of-range elements load as 0). */
#define BM 64
#define BN 64
#define BK 16
__global__ void sgemm_nt(const float *__restrict__ A, const float *__restrict__ B,
                         float *__restrict__ C, int M, int N, int K, float alpha) {
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = 0; i < 4; i++) {
            int e = threadIdx.x + 256 * i;
            int r = e / BK, kk = e % BK, gk = k0 + kk;
            int ga = row0 + r, gb = col0 + r;
            As[kk][r] = (ga < M && gk < K) ? A[(size_t)ga * K + gk] : 0.0f;
            Bs[kk][r] = (gb < N && gk < K) ? B[(size_t)gb * K + gk] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = As[kk][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; j++) b[j] = Bs[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int r = row0 + ty + 16 * i;
        if (r >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int c = col0 + tx + 16 * j;
            if (c < N) C[(size_t)r * N + c] = alpha * acc[i][j];
        }
    }
}

/* ---- top-k: one warp per query -------------------------------------------------------
 * D holds -2 q.r for the chunk. Distance = (qn + rn) + D. Each lane scans columns
 * lane, lane+32, ... (coalesced) and keeps its own sorted list of the k best in shared
 * memory (layout [pos][lane]: conflict-free). The 32 lists are then merged: k rounds, each a
 * warp-wide argmin over the lanes' list heads, ordered by (distance, reference index) so ties
 * go to the lower index like the CPU reference. The winners' indices are saved (for the
 * mismatch analysis) and voted on; ties in the vote go to the smallest label. */
__device__ __forceinline__ bool lex_less(float d1, int i1, float d2, int i2) {
    return d1 < d2 || (d1 == d2 && i1 < i2);
}

__global__ void topk_vote(const float *__restrict__ D, const float *__restrict__ qn,
                          const float *__restrict__ rn, const int *__restrict__ ref_y,
                          int n_ref, int rows, int q_off, int k, int *nbr, int *pred) {
    extern __shared__ float smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int q = blockIdx.x * WARPS + warp; /* row inside the chunk */
    if (q >= rows) return;                   /* whole warp exits together */
    float *s_d = smem + (size_t)warp * k * 32;
    int *s_i = (int *)(smem + (size_t)WARPS * k * 32) + (size_t)warp * k * 32;

    const float qnorm = qn[q];
    const float *row = D + (size_t)q * n_ref;
    int filled = 0;
    for (int j = lane; j < n_ref; j += 32) {
        float d = (qnorm + rn[j]) + row[j];
        int pos;
        if (filled < k) pos = filled++;
        else if (d < s_d[(k - 1) * 32 + lane]) pos = k - 1;
        else continue;
        while (pos > 0 && s_d[(pos - 1) * 32 + lane] > d) {
            s_d[pos * 32 + lane] = s_d[(pos - 1) * 32 + lane];
            s_i[pos * 32 + lane] = s_i[(pos - 1) * 32 + lane];
            pos--;
        }
        s_d[pos * 32 + lane] = d;
        s_i[pos * 32 + lane] = j;
    }
    __syncwarp();

    int head = 0;
    int votes[MAX_LABELS];
    for (int c = 0; c < MAX_LABELS; c++) votes[c] = 0;
    for (int r = 0; r < k; r++) {
        float d = INFINITY;
        int idx = INT_MAX;
        if (head < filled) { d = s_d[head * 32 + lane]; idx = s_i[head * 32 + lane]; }
        float bd = d;
        int bi = idx;
        for (int off = 16; off > 0; off >>= 1) {
            float od = __shfl_xor_sync(0xffffffffu, bd, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (lex_less(od, oi, bd, bi)) { bd = od; bi = oi; }
        }
        if (idx == bi) head++; /* indices are unique, so exactly one lane advances */
        if (lane == 0) {
            nbr[(size_t)(q_off + q) * k + r] = bi;
            votes[ref_y[bi]]++;
        }
    }
    if (lane == 0) {
        int best = 0;
        for (int c = 1; c < MAX_LABELS; c++)
            if (votes[c] > votes[best]) best = c;
        pred[q_off + q] = best;
    }
}

/* ---- host ---------------------------------------------------------------------------- */
static double accuracy(const int *pred, const int *truth, int n) {
    int hit = 0;
    for (int i = 0; i < n; i++) hit += pred[i] == truth[i];
    return (double)hit / n;
}

/* Re-examine the queries whose label differs from the CPU reference. For each one, find the
 * exact k nearest in double precision and compare with the neighbours the GPU returned. The
 * points in the symmetric difference must all lie within `tol` (relative to max(d_k, 1)) of
 * the k-th exact distance for the flip to count as a genuine near-tie. */
static int analyze_mismatches(const Split *s, int k, const int *pred, const int *cpu_pred,
                              const int *nbr, double tol, long *n_real, double *max_gap) {
    const int nf = s->n_features;
    double *dist = (double *)malloc((size_t)s->n_ref * sizeof(double));
    int *order = (int *)malloc((size_t)s->n_ref * sizeof(int));
    char *in_exact = (char *)calloc((size_t)s->n_ref, 1);
    char *in_gpu = (char *)calloc((size_t)s->n_ref, 1);
    long near = 0;
    *n_real = 0;
    *max_gap = 0.0;
    if (!dist || !order || !in_exact || !in_gpu) { fprintf(stderr, "out of memory\n"); exit(1); }

    for (int q = 0; q < s->n_query; q++) {
        if (pred[q] == cpu_pred[q]) continue;
        const float *qx = s->query_x + (size_t)q * nf;
        for (int j = 0; j < s->n_ref; j++) {
            const float *rx = s->ref_x + (size_t)j * nf;
            double d = 0;
            for (int f = 0; f < nf; f++) { double t = (double)qx[f] - rx[f]; d += t * t; }
            dist[j] = d;
        }
        /* k smallest by (distance, index): simple selection into `order` */
        int cnt = 0;
        for (int j = 0; j < s->n_ref; j++) {
            int pos;
            if (cnt < k) pos = cnt++;
            else if (dist[j] < dist[order[k - 1]]) pos = k - 1;
            else continue;
            while (pos > 0 && dist[order[pos - 1]] > dist[j]) { order[pos] = order[pos - 1]; pos--; }
            order[pos] = j;
        }
        double dk = dist[order[k - 1]];
        for (int r = 0; r < k; r++) { in_exact[order[r]] = 1; in_gpu[nbr[(size_t)q * k + r]] = 1; }
        double gap = 0.0, scale = dk > 1.0 ? dk : 1.0;
        for (int r = 0; r < k; r++) {
            int e = order[r], g = nbr[(size_t)q * k + r];
            if (!in_gpu[e]) { double v = (dk - dist[e]) / scale; if (v > gap) gap = v; }
            if (!in_exact[g]) { double v = (dist[g] - dk) / scale; if (v > gap) gap = v; }
        }
        for (int r = 0; r < k; r++) { in_exact[order[r]] = 0; in_gpu[nbr[(size_t)q * k + r]] = 0; }
        if (gap > *max_gap) *max_gap = gap;
        if (gap <= tol) near++;
        else {
            (*n_real)++;
            fprintf(stderr, "  query %d: label %d vs CPU %d, neighbour sets differ with relative gap %.3g > %.3g\n",
                    q, pred[q], cpu_pred[q], gap, tol);
        }
    }
    free(dist); free(order); free(in_exact); free(in_gpu);
    return (int)near;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [--data DIR] [--k K] [--gemm own|cublas] [--chunk Q] [--reps N]\n"
            "          [--check CPU_LABELS] [--tol T] [--out-labels FILE] [--results CSV] [--no-csv]\n"
            "  --data DIR         split folder (default data/20k_20k_s77)\n"
            "  --k K              neighbours (default 3)\n"
            "  --gemm own|cublas  who computes -2 Q.R^T (default own)\n"
            "  --chunk Q          queries per chunk; the Q x n_ref block must fit in VRAM\n"
            "                     (default: as many as fit in 1 GiB, at most 4096)\n"
            "  --reps N           timed runs after one warm-up; medians are reported (default 3)\n"
            "  --check FILE       labels from knn_cpu for the same data and k; mismatches are\n"
            "                     counted and each one is classified (near-tie or real)\n"
            "  --tol T            near-tie tolerance, relative to max(d_k, 1) (default 1e-4)\n"
            "  --out-labels FILE  save the predicted labels (int32, one per query)\n"
            "  --results CSV      append one row here (default results/benchmarks.csv)\n"
            "  --no-csv           do not write a CSV row\n",
            prog);
}

int main(int argc, char **argv) {
    const char *data = "data/20k_20k_s77";
    const char *check = NULL, *out_labels = NULL, *gemm = "own";
    const char *csv = "results/benchmarks.csv";
    int k = 3, chunk = 0, reps = 3, write_csv = 1;
    double tol = 1e-4;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int has_val = i + 1 < argc;
        if (!strcmp(a, "--data") && has_val) data = argv[++i];
        else if (!strcmp(a, "--k") && has_val) k = atoi(argv[++i]);
        else if (!strcmp(a, "--gemm") && has_val) gemm = argv[++i];
        else if (!strcmp(a, "--chunk") && has_val) chunk = atoi(argv[++i]);
        else if (!strcmp(a, "--reps") && has_val) reps = atoi(argv[++i]);
        else if (!strcmp(a, "--check") && has_val) check = argv[++i];
        else if (!strcmp(a, "--tol") && has_val) tol = atof(argv[++i]);
        else if (!strcmp(a, "--out-labels") && has_val) out_labels = argv[++i];
        else if (!strcmp(a, "--results") && has_val) csv = argv[++i];
        else if (!strcmp(a, "--no-csv")) write_csv = 0;
        else { usage(argv[0]); return 2; }
    }
    const int use_cublas = !strcmp(gemm, "cublas");
    if (!use_cublas && strcmp(gemm, "own")) { usage(argv[0]); return 2; }

    Split s;
    if (split_load(data, &s)) return 1;
    if (k < 1 || k > s.n_ref || reps < 1 || chunk < 0 || s.n_features > NF_MAX) {
        fprintf(stderr, "need 1 <= k <= n_ref (%d), reps >= 1, chunk >= 0\n", s.n_ref);
        return 2;
    }
    if (chunk == 0) {
        size_t fit = ((size_t)1 << 30) / ((size_t)s.n_ref * sizeof(float));
        chunk = (int)(fit < 4096 ? fit : 4096);
        if (chunk < 1) chunk = 1;
    }
    if (chunk > s.n_query) chunk = s.n_query;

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

    /* shared memory of the top-k kernel: WARPS lists of k (float + int) per lane */
    const size_t smem = (size_t)WARPS * k * 32 * (sizeof(float) + sizeof(int));
    if (smem > (size_t)prop.sharedMemPerBlockOptin) {
        fprintf(stderr, "k=%d needs %zu bytes of shared memory per block, the GPU allows %zu\n",
                k, smem, (size_t)prop.sharedMemPerBlockOptin);
        return 2;
    }
    CUDA_CHECK(cudaFuncSetAttribute(topk_vote, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));

    const int nf = s.n_features;
    const size_t ref_bytes = (size_t)s.n_ref * nf * sizeof(float);
    const size_t query_bytes = (size_t)s.n_query * nf * sizeof(float);
    const size_t block_bytes = (size_t)chunk * s.n_ref * sizeof(float);

    float *d_ref_x, *d_query_x, *d_D, *d_rn, *d_qn;
    int *d_ref_y, *d_nbr, *d_pred;
    CUDA_CHECK(cudaMalloc(&d_ref_x, ref_bytes));
    CUDA_CHECK(cudaMalloc(&d_ref_y, (size_t)s.n_ref * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_query_x, query_bytes));
    CUDA_CHECK(cudaMalloc(&d_D, block_bytes));
    CUDA_CHECK(cudaMalloc(&d_rn, (size_t)s.n_ref * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qn, (size_t)s.n_query * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nbr, (size_t)s.n_query * k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pred, (size_t)s.n_query * sizeof(int)));

    cublasHandle_t blas = NULL;
    if (use_cublas) {
        CUBLAS_CHECK(cublasCreate(&blas));
        CUBLAS_CHECK(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH)); /* full FP32, no TF32 */
    }

    const int n_chunks = (s.n_query + chunk - 1) / chunk;
    int *pred = (int *)malloc((size_t)s.n_query * sizeof *pred);
    int *nbr = (int *)malloc((size_t)s.n_query * k * sizeof *nbr);
    double *t_h2d = (double *)malloc((size_t)reps * sizeof(double));
    double *t_ker = (double *)malloc((size_t)reps * sizeof(double));
    double *t_d2h = (double *)malloc((size_t)reps * sizeof(double));
    double *t_tot = (double *)malloc((size_t)reps * sizeof(double));
    double *t_gemm = (double *)malloc((size_t)reps * sizeof(double));
    double *t_topk = (double *)malloc((size_t)reps * sizeof(double));

    cudaEvent_t e[4], *c_ev = (cudaEvent_t *)malloc((size_t)(3 * n_chunks) * sizeof(cudaEvent_t));
    for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventCreate(&e[i]));
    for (int i = 0; i < 3 * n_chunks; i++) CUDA_CHECK(cudaEventCreate(&c_ev[i]));

    const float alpha = -2.0f, beta = 0.0f;
    for (int r = -1; r < reps; r++) { /* r = -1 is the warm-up */
        CUDA_CHECK(cudaEventRecord(e[0]));
        CUDA_CHECK(cudaMemcpy(d_ref_x, s.ref_x, ref_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ref_y, s.ref_y, (size_t)s.n_ref * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_query_x, s.query_x, query_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e[1]));

        row_norms<<<(s.n_ref + 255) / 256, 256>>>(d_ref_x, s.n_ref, nf, d_rn);
        row_norms<<<(s.n_query + 255) / 256, 256>>>(d_query_x, s.n_query, nf, d_qn);
        CUDA_CHECK_LAUNCH();
        for (int c = 0; c < n_chunks; c++) {
            const int q_off = c * chunk;
            const int rows = s.n_query - q_off < chunk ? s.n_query - q_off : chunk;
            const float *A = d_query_x + (size_t)q_off * nf;
            CUDA_CHECK(cudaEventRecord(c_ev[3 * c]));
            if (use_cublas) {
                /* row-major C (rows x n_ref) = A (rows x nf) * R^T is, seen column-major,
                 * C^T (n_ref x rows) = R^T-op * A-op: op(R)=T of the nf x n_ref view of ref_x */
                CUBLAS_CHECK(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.n_ref, rows, nf, &alpha,
                                         d_ref_x, nf, A, nf, &beta, d_D, s.n_ref));
            } else {
                dim3 grid((s.n_ref + BN - 1) / BN, (rows + BM - 1) / BM);
                sgemm_nt<<<grid, 256>>>(A, d_ref_x, d_D, rows, s.n_ref, nf, alpha);
            }
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaEventRecord(c_ev[3 * c + 1]));
            topk_vote<<<(rows + WARPS - 1) / WARPS, 32 * WARPS, smem>>>(
                d_D, d_qn + q_off, d_rn, d_ref_y, s.n_ref, rows, q_off, k, d_nbr, d_pred);
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaEventRecord(c_ev[3 * c + 2]));
        }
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
        double g = 0, tk = 0;
        for (int ch = 0; ch < n_chunks; ch++) {
            float x, y;
            CUDA_CHECK(cudaEventElapsedTime(&x, c_ev[3 * ch], c_ev[3 * ch + 1]));
            CUDA_CHECK(cudaEventElapsedTime(&y, c_ev[3 * ch + 1], c_ev[3 * ch + 2]));
            g += x; tk += y;
        }
        t_gemm[r] = g; t_topk[r] = tk;
    }
    /* neighbour indices for the mismatch analysis: copied outside the timed runs */
    CUDA_CHECK(cudaMemcpy(nbr, d_nbr, (size_t)s.n_query * k * sizeof(int), cudaMemcpyDeviceToHost));

    double h2d = median(t_h2d, reps), ker = median(t_ker, reps);
    double d2h = median(t_d2h, reps), tot = median(t_tot, reps);
    double gemm_ms = median(t_gemm, reps), topk_ms = median(t_topk, reps);
    double acc = accuracy(pred, s.query_y, s.n_query);

    long mismatches = -1, n_real = 0, n_near = 0;
    double max_gap = 0;
    if (check) {
        mismatches = 0;
        for (int i = 0; i < s.n_query; i++) mismatches += pred[i] != cpu_pred[i];
        if (mismatches)
            n_near = analyze_mismatches(&s, k, pred, cpu_pred, nbr, tol, &n_real, &max_gap);
    }

    char cfg[64];
    snprintf(cfg, sizeof cfg, "%s chunk%d", gemm, chunk); /* no comma, keeps the CSV valid */

    printf("cuda v2 (%s gemm)  k=%-3d  n_ref=%d n_query=%d  chunk=%d (%d chunks, %.0f MB block)  %s\n",
           gemm, k, s.n_ref, s.n_query, chunk, n_chunks, block_bytes / 1e6, gpu);
    printf("  h2d=%.3f ms  kernel=%.3f ms  d2h=%.3f ms  total=%.3f ms (median of %d)\n", h2d, ker, d2h, tot, reps);
    printf("  kernel breakdown: gemm=%.3f ms  topk=%.3f ms  (rest: norms)\n", gemm_ms, topk_ms);
    printf("  accuracy=%.4f", acc);
    if (check) printf("  mismatches vs CPU=%ld", mismatches);
    printf("\n");
    if (check && mismatches)
        printf("  mismatch analysis: %ld near-ties (max relative gap %.3g, tolerance %.3g), %ld real\n",
               n_near, max_gap, tol, n_real);

    int rc = (check && n_real != 0) ? 3 : 0; /* near-tie flips are expected; anything else is a bug */
    if (out_labels && labels_save(out_labels, pred, s.n_query)) rc = 1;
    if (write_csv) {
        char cpu[128], dataset[128];
        cpu_name(cpu, sizeof cpu);
        path_basename(data, dataset, sizeof dataset);
        ResultRow row;
        memset(&row, 0, sizeof row);
        row.impl = "cuda"; row.variant = use_cublas ? "v2-cublas" : "v2-own"; row.dataset = dataset;
        row.k = k; row.n_ref = s.n_ref; row.n_query = s.n_query; row.config = cfg;
        row.h2d_ms = h2d; row.kernel_ms = ker; row.d2h_ms = d2h; row.total_ms = tot;
        row.accuracy = acc; row.mismatches = mismatches; row.gpu = gpu; row.cpu = cpu;
        if (results_append(csv, &row)) rc = 1;
    }

    for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventDestroy(e[i]));
    for (int i = 0; i < 3 * n_chunks; i++) CUDA_CHECK(cudaEventDestroy(c_ev[i]));
    if (use_cublas) CUBLAS_CHECK(cublasDestroy(blas));
    CUDA_CHECK(cudaFree(d_ref_x)); CUDA_CHECK(cudaFree(d_ref_y)); CUDA_CHECK(cudaFree(d_query_x));
    CUDA_CHECK(cudaFree(d_D)); CUDA_CHECK(cudaFree(d_rn)); CUDA_CHECK(cudaFree(d_qn));
    CUDA_CHECK(cudaFree(d_nbr)); CUDA_CHECK(cudaFree(d_pred));
    free(pred); free(nbr); free(cpu_pred); free(c_ev);
    free(t_h2d); free(t_ker); free(t_d2h); free(t_tot); free(t_gemm); free(t_topk);
    split_free(&s);
    return rc;
}
