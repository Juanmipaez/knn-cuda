/* knn_cpu.c — single-thread brute-force kNN: the reference implementation.
 *
 * Deliberately plain loops. Every other implementation (OpenMP, CUDA) is checked
 * against the labels this program writes. Build flags matter: -O3 is fine, but
 * -ffast-math and FMA contraction are not (see the Makefile).
 */
#include "common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Classify one query: returns the predicted label.
 * best_d / best_y are scratch arrays of length k, kept sorted by distance. */
static int classify(const Split *s, const float *q, int k, float *best_d, int *best_y) {
    const int nf = s->n_features;
    int filled = 0;

    for (int r = 0; r < s->n_ref; r++) {
        const float *p = s->ref_x + (size_t)r * nf;
        float d = 0.0f;
        for (int f = 0; f < nf; f++) {
            float diff = q[f] - p[f];
            d += diff * diff;
        }

        /* Strict comparisons everywhere: on equal distance the point seen first
         * (lower reference index) stays ahead of the later one. */
        int pos;
        if (filled < k) {
            pos = filled++;
        } else if (d < best_d[k - 1]) {
            pos = k - 1;
        } else {
            continue;
        }
        while (pos > 0 && best_d[pos - 1] > d) {
            best_d[pos] = best_d[pos - 1];
            best_y[pos] = best_y[pos - 1];
            pos--;
        }
        best_d[pos] = d;
        best_y[pos] = s->ref_y[r];
    }

    int votes[MAX_LABELS] = {0};
    for (int i = 0; i < k; i++) votes[best_y[i]]++;
    int best = 0;
    for (int c = 1; c < MAX_LABELS; c++)
        if (votes[c] > votes[best]) best = c; /* strict: smallest label wins ties */
    return best;
}

static void knn_cpu(const Split *s, int k, int *pred) {
    float *best_d = malloc((size_t)k * sizeof *best_d);
    int *best_y = malloc((size_t)k * sizeof *best_y);
    for (int i = 0; i < s->n_query; i++)
        pred[i] = classify(s, s->query_x + (size_t)i * s->n_features, k, best_d, best_y);
    free(best_d);
    free(best_y);
}

static double accuracy(const int *pred, const int *truth, int n) {
    int hit = 0;
    for (int i = 0; i < n; i++) hit += pred[i] == truth[i];
    return (double)hit / n;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [--data DIR] [--k K] [--reps N] [--out-labels FILE] [--results CSV]\n"
            "  --data DIR         split folder (default data/20k_20k_s77)\n"
            "  --k K              neighbours (default 3)\n"
            "  --reps N           timed runs after one warm-up; the median is reported (default 3)\n"
            "  --out-labels FILE  save the predicted labels (int32, one per query)\n"
            "  --results CSV      append one row here (default results/benchmarks.csv)\n"
            "  --no-csv           do not write a CSV row\n",
            prog);
}

int main(int argc, char **argv) {
    const char *data = "data/20k_20k_s77";
    const char *out_labels = NULL;
    const char *csv = "results/benchmarks.csv";
    int k = 3, reps = 3, write_csv = 1;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int has_val = i + 1 < argc;
        if (!strcmp(a, "--data") && has_val) data = argv[++i];
        else if (!strcmp(a, "--k") && has_val) k = atoi(argv[++i]);
        else if (!strcmp(a, "--reps") && has_val) reps = atoi(argv[++i]);
        else if (!strcmp(a, "--out-labels") && has_val) out_labels = argv[++i];
        else if (!strcmp(a, "--results") && has_val) csv = argv[++i];
        else if (!strcmp(a, "--no-csv")) write_csv = 0;
        else { usage(argv[0]); return 2; }
    }

    Split s;
    if (split_load(data, &s)) return 1;
    if (k < 1 || k > s.n_ref || reps < 1) {
        fprintf(stderr, "need 1 <= k <= n_ref (%d) and reps >= 1\n", s.n_ref);
        return 2;
    }

    int *pred = malloc((size_t)s.n_query * sizeof *pred);
    double *times = malloc((size_t)reps * sizeof *times);

    knn_cpu(&s, k, pred); /* warm-up */
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        knn_cpu(&s, k, pred);
        times[r] = (now_sec() - t0) * 1e3;
    }
    double ms = median(times, reps);
    double acc = accuracy(pred, s.query_y, s.n_query);

    printf("cpu ref  k=%-3d  n_ref=%d n_query=%d  time=%.1f ms (median of %d)  accuracy=%.4f\n",
           k, s.n_ref, s.n_query, ms, reps, acc);

    int rc = 0;
    if (out_labels && labels_save(out_labels, pred, s.n_query)) rc = 1;
    if (write_csv) {
        char cpu[128], dataset[128];
        cpu_name(cpu, sizeof cpu);
        path_basename(data, dataset, sizeof dataset);
        ResultRow row = {.impl = "cpu", .variant = "ref", .dataset = dataset,
                         .k = k, .n_ref = s.n_ref, .n_query = s.n_query, .config = "1 thread",
                         .h2d_ms = NAN, .kernel_ms = NAN, .d2h_ms = NAN, .total_ms = ms,
                         .accuracy = acc, .mismatches = -1, .gpu = NULL, .cpu = cpu};
        if (results_append(csv, &row)) rc = 1;
    }

    free(pred);
    free(times);
    split_free(&s);
    return rc;
}
