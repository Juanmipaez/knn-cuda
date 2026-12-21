/* knn_omp.c — OpenMP brute-force kNN: the fair multi-core CPU baseline.
 *
 * Same algorithm and same float operation order as knn_cpu.c; the only change is
 * that queries are spread over threads. Queries are independent, so each thread
 * keeps its own top-k scratch arrays and writes its own slice of the output: no
 * locks, no atomics, and the labels must be identical to the single-thread ones
 * (--check verifies it).
 *
 * The classify() loop is a copy of knn_cpu.c on purpose: the reference stays
 * standalone and plain, and --check catches any drift between the two.
 */
#include "common.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        if (votes[c] > votes[best]) best = c;
    return best;
}

/* schedule(runtime): the kind and chunk are set once in main (--chunk). */
static void knn_omp(const Split *s, int k, int *pred) {
    #pragma omp parallel
    {
        float *best_d = malloc((size_t)k * sizeof *best_d);
        int *best_y = malloc((size_t)k * sizeof *best_y);
        #pragma omp for schedule(runtime)
        for (int i = 0; i < s->n_query; i++)
            pred[i] = classify(s, s->query_x + (size_t)i * s->n_features, k, best_d, best_y);
        free(best_d);
        free(best_y);
    }
}

static double accuracy(const int *pred, const int *truth, int n) {
    int hit = 0;
    for (int i = 0; i < n; i++) hit += pred[i] == truth[i];
    return (double)hit / n;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [--data DIR] [--k K] [--threads T] [--chunk C] [--reps N]\n"
            "          [--note TEXT] [--check CPU_LABELS] [--out-labels FILE] [--results CSV] [--no-csv]\n"
            "  --data DIR         split folder (default data/20k_20k_s77)\n"
            "  --k K              neighbours (default 3)\n"
            "  --threads T        OpenMP threads (default: all hardware threads)\n"
            "  --chunk C          queries per scheduling chunk, dynamic schedule (default 16);\n"
            "                     0 = static schedule (one contiguous block per thread)\n"
            "  --note TEXT        free text appended to the CSV config cell (e.g. \"taskset 8-23\")\n"
            "  --reps N           timed runs after one warm-up; the median is reported (default 3)\n"
            "  --check FILE       labels from knn_cpu for the same data and k; counts mismatches\n"
            "  --out-labels FILE  save the predicted labels (int32, one per query)\n"
            "  --results CSV      append one row here (default results/benchmarks.csv)\n"
            "  --no-csv           do not write a CSV row\n",
            prog);
}

int main(int argc, char **argv) {
    const char *data = "data/20k_20k_s77";
    const char *check = NULL, *out_labels = NULL, *note = NULL;
    const char *csv = "results/benchmarks.csv";
    int k = 3, reps = 3, write_csv = 1, threads = omp_get_max_threads(), chunk = 16;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int has_val = i + 1 < argc;
        if (!strcmp(a, "--data") && has_val) data = argv[++i];
        else if (!strcmp(a, "--k") && has_val) k = atoi(argv[++i]);
        else if (!strcmp(a, "--threads") && has_val) threads = atoi(argv[++i]);
        else if (!strcmp(a, "--chunk") && has_val) chunk = atoi(argv[++i]);
        else if (!strcmp(a, "--note") && has_val) note = argv[++i];
        else if (!strcmp(a, "--reps") && has_val) reps = atoi(argv[++i]);
        else if (!strcmp(a, "--check") && has_val) check = argv[++i];
        else if (!strcmp(a, "--out-labels") && has_val) out_labels = argv[++i];
        else if (!strcmp(a, "--results") && has_val) csv = argv[++i];
        else if (!strcmp(a, "--no-csv")) write_csv = 0;
        else { usage(argv[0]); return 2; }
    }

    Split s;
    if (split_load(data, &s)) return 1;
    if (k < 1 || k > s.n_ref || reps < 1 || threads < 1 || chunk < 0) {
        fprintf(stderr, "need 1 <= k <= n_ref (%d), reps >= 1, threads >= 1, chunk >= 0\n", s.n_ref);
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

    omp_set_num_threads(threads);
    if (chunk > 0) omp_set_schedule(omp_sched_dynamic, chunk);
    else omp_set_schedule(omp_sched_static, 0);

    int *pred = malloc((size_t)s.n_query * sizeof *pred);
    double *times = malloc((size_t)reps * sizeof *times);

    knn_omp(&s, k, pred); /* warm-up */
    for (int r = 0; r < reps; r++) {
        double t0 = omp_get_wtime();
        knn_omp(&s, k, pred);
        times[r] = (omp_get_wtime() - t0) * 1e3;
    }
    double ms = median(times, reps);
    double acc = accuracy(pred, s.query_y, s.n_query);

    long mismatches = -1;
    if (check) {
        mismatches = 0;
        for (int i = 0; i < s.n_query; i++) mismatches += pred[i] != cpu_pred[i];
    }

    char sched[32];
    if (chunk > 0) snprintf(sched, sizeof sched, "dynamic:%d", chunk);
    else snprintf(sched, sizeof sched, "static");
    char config[160];
    snprintf(config, sizeof config, "%d threads %s%s%s", threads, sched, note ? " " : "", note ? note : "");

    printf("omp      k=%-3d  n_ref=%d n_query=%d  %s  time=%.1f ms (median of %d)  accuracy=%.4f",
           k, s.n_ref, s.n_query, config, ms, reps, acc);
    if (check) printf("  mismatches vs CPU=%ld", mismatches);
    printf("\n");

    int rc = (check && mismatches != 0) ? 3 : 0;
    if (out_labels && labels_save(out_labels, pred, s.n_query)) rc = 1;
    if (write_csv) {
        char cpu[128], dataset[128];
        cpu_name(cpu, sizeof cpu);
        path_basename(data, dataset, sizeof dataset);
        ResultRow row = {.impl = "omp", .variant = "ref", .dataset = dataset,
                         .k = k, .n_ref = s.n_ref, .n_query = s.n_query, .config = config,
                         .h2d_ms = NAN, .kernel_ms = NAN, .d2h_ms = NAN, .total_ms = ms,
                         .accuracy = acc, .mismatches = mismatches, .gpu = NULL, .cpu = cpu};
        if (results_append(csv, &row)) rc = 1;
    }

    free(cpu_pred);
    free(pred);
    free(times);
    split_free(&s);
    return rc;
}
