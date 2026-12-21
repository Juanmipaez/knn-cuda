/* common.h — shared types and helpers for every knn-cuda implementation.
 *
 * Algorithm spec (must hold for CPU, OpenMP and GPU code alike):
 *   - distance  : squared Euclidean over the features, no sqrt. The sum runs over
 *                 the features in index order, in float, with no FMA contraction
 *                 (so v0/v1 GPU kernels built with -fmad=false match bit for bit).
 *   - neighbours: the k reference points with the smallest distance. If several
 *                 points share the same distance at the k-th place, the one with
 *                 the LOWER reference index is kept.
 *   - vote      : most frequent label among the k neighbours; ties -> smallest label.
 */
#ifndef KNN_COMMON_H
#define KNN_COMMON_H

#include <stddef.h>

#define MAX_LABELS 16 /* labels must lie in [0, MAX_LABELS); covtype uses 1..7 */

/* A split loaded from data/<name>/ (format: docs/data_format.md). */
typedef struct {
    int n_ref, n_query, n_features;
    float *ref_x;   /* n_ref   * n_features, row-major */
    int   *ref_y;   /* n_ref */
    float *query_x; /* n_query * n_features, row-major */
    int   *query_y; /* n_query, true labels (only for accuracy) */
} Split;

/* One row of results/benchmarks.csv. Use NAN (doubles) or -1 (mismatches)
 * for "not applicable"; they are written as empty cells. */
typedef struct {
    const char *impl;    /* "cpu", "omp", "cuda" */
    const char *variant; /* "ref", "v0", ...     */
    const char *dataset; /* split folder name    */
    int k, n_ref, n_query;
    const char *config;  /* threads / launch config, free text */
    double h2d_ms, kernel_ms, d2h_ms, total_ms;
    double accuracy;     /* fraction in [0,1] */
    long   mismatches;   /* label mismatches vs the CPU reference, -1 if n/a */
    const char *gpu;     /* NULL for CPU-only runs */
    const char *cpu;
} ResultRow;

/* io.c ---------------------------------------------------------------- */
#ifdef __cplusplus
extern "C" {
#endif
int    split_load(const char *dir, Split *s); /* 0 on success, -1 on error (message on stderr) */
void   split_free(Split *s);
int    labels_save(const char *path, const int *labels, int n);
int    labels_load(const char *path, int **labels, int *n); /* caller frees */
int    results_append(const char *csv_path, const ResultRow *row); /* writes header if file is new */
double now_sec(void);                         /* CLOCK_MONOTONIC, seconds */
double median(const double *v, int n);        /* does not modify v */
void   cpu_name(char *buf, size_t n);         /* from /proc/cpuinfo */
void   path_basename(const char *path, char *buf, size_t n); /* last component, ignoring trailing '/' */
#ifdef __cplusplus
}
#endif

#endif
