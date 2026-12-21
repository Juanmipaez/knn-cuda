/* io.c — loading splits, saving labels, CSV results, small helpers. */
#define _POSIX_C_SOURCE 200809L
#include "common.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- meta.json: only three integers are needed, no JSON parser ---------- */

static int meta_int(const char *text, const char *key, int *out) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(text, pat);
    if (!p) return -1;
    p = strchr(p + strlen(pat), ':');
    if (!p) return -1;
    char *end;
    long v = strtol(p + 1, &end, 10);
    if (end == p + 1) return -1;
    *out = (int)v;
    return 0;
}

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "%s: read failed\n", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[n] = '\0';
    fclose(f);
    return buf;
}

/* Reads exactly count items of size elem from path; the file size must match. */
static void *read_bin(const char *path, size_t count, size_t elem) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    if ((size_t)bytes != count * elem) {
        fprintf(stderr, "%s: size is %ld bytes, meta.json says %zu\n", path, bytes, count * elem);
        fclose(f);
        return NULL;
    }
    void *buf = malloc(count * elem);
    if (!buf || fread(buf, elem, count, f) != count) {
        fprintf(stderr, "%s: read failed\n", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return buf;
}

static int check_labels(const char *what, const int *y, int n) {
    for (int i = 0; i < n; i++) {
        if (y[i] < 0 || y[i] >= MAX_LABELS) {
            fprintf(stderr, "%s[%d] = %d is outside [0, %d)\n", what, i, y[i], MAX_LABELS);
            return -1;
        }
    }
    return 0;
}

int split_load(const char *dir, Split *s) {
    memset(s, 0, sizeof *s);
    char path[1024];

    snprintf(path, sizeof path, "%s/meta.json", dir);
    char *meta = read_text(path);
    if (!meta) return -1;
    int ok = meta_int(meta, "n_ref", &s->n_ref) == 0 &&
             meta_int(meta, "n_query", &s->n_query) == 0 &&
             meta_int(meta, "n_features", &s->n_features) == 0;
    free(meta);
    if (!ok || s->n_ref <= 0 || s->n_query <= 0 || s->n_features <= 0) {
        fprintf(stderr, "%s: cannot read n_ref / n_query / n_features\n", path);
        return -1;
    }

    size_t nr = (size_t)s->n_ref, nq = (size_t)s->n_query, nf = (size_t)s->n_features;
    snprintf(path, sizeof path, "%s/ref_x.bin", dir);   s->ref_x   = read_bin(path, nr * nf, sizeof(float));
    snprintf(path, sizeof path, "%s/ref_y.bin", dir);   s->ref_y   = read_bin(path, nr, sizeof(int));
    snprintf(path, sizeof path, "%s/query_x.bin", dir); s->query_x = read_bin(path, nq * nf, sizeof(float));
    snprintf(path, sizeof path, "%s/query_y.bin", dir); s->query_y = read_bin(path, nq, sizeof(int));

    if (!s->ref_x || !s->ref_y || !s->query_x || !s->query_y ||
        check_labels("ref_y", s->ref_y, s->n_ref) || check_labels("query_y", s->query_y, s->n_query)) {
        split_free(s);
        return -1;
    }
    return 0;
}

void split_free(Split *s) {
    free(s->ref_x);
    free(s->ref_y);
    free(s->query_x);
    free(s->query_y);
    memset(s, 0, sizeof *s);
}

/* ---- predicted labels: raw int32, one per query -------------------------- */

int labels_save(const char *path, const int *labels, int n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    int ok = fwrite(labels, sizeof(int), (size_t)n, f) == (size_t)n;
    ok &= fclose(f) == 0;
    if (!ok) fprintf(stderr, "%s: write failed\n", path);
    return ok ? 0 : -1;
}

int labels_load(const char *path, int **labels, int *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (bytes < 0 || bytes % (long)sizeof(int) != 0) {
        fprintf(stderr, "%s: size %ld is not a multiple of 4\n", path, bytes);
        fclose(f);
        return -1;
    }
    *n = (int)(bytes / (long)sizeof(int));
    *labels = malloc((size_t)bytes + 1);
    if (!*labels || fread(*labels, sizeof(int), (size_t)*n, f) != (size_t)*n) {
        fprintf(stderr, "%s: read failed\n", path);
        free(*labels);
        *labels = NULL;
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}

/* ---- results CSV ---------------------------------------------------------- */

static void put_num(FILE *f, double v, const char *fmt) {
    if (!isnan(v)) fprintf(f, fmt, v);
}

int results_append(const char *csv_path, const ResultRow *r) {
    FILE *f = fopen(csv_path, "a");
    if (!f) { perror(csv_path); return -1; }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fputs("implementation,variant,dataset,k,n_ref,n_query,config,"
              "h2d_ms,kernel_ms,d2h_ms,total_ms,accuracy,mismatches,gpu,cpu,date\n", f);

    char date[32];
    time_t t = time(NULL);
    strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S", localtime(&t));

    /* CSV cells are not quoted: a comma in the free-text config would shift every column. */
    char config[256];
    snprintf(config, sizeof config, "%s", r->config);
    for (char *c = config; *c; c++)
        if (*c == ',' || *c == '\n') *c = ';';

    fprintf(f, "%s,%s,%s,%d,%d,%d,%s,", r->impl, r->variant, r->dataset, r->k, r->n_ref, r->n_query, config);
    put_num(f, r->h2d_ms, "%.3f");    fputc(',', f);
    put_num(f, r->kernel_ms, "%.3f"); fputc(',', f);
    put_num(f, r->d2h_ms, "%.3f");    fputc(',', f);
    put_num(f, r->total_ms, "%.3f");  fputc(',', f);
    put_num(f, r->accuracy, "%.6f");  fputc(',', f);
    if (r->mismatches >= 0) fprintf(f, "%ld", r->mismatches);
    fprintf(f, ",%s,%s,%s\n", r->gpu ? r->gpu : "", r->cpu ? r->cpu : "", date);

    int ok = fclose(f) == 0;
    return ok ? 0 : -1;
}

/* ---- small helpers -------------------------------------------------------- */

double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

double median(const double *v, int n) {
    double *c = malloc((size_t)n * sizeof *c);
    memcpy(c, v, (size_t)n * sizeof *c);
    qsort(c, (size_t)n, sizeof *c, cmp_double);
    double m = (n % 2) ? c[n / 2] : 0.5 * (c[n / 2 - 1] + c[n / 2]);
    free(c);
    return m;
}

void cpu_name(char *buf, size_t n) {
    snprintf(buf, n, "unknown");
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, "model name", 10) == 0) {
            char *p = strchr(line, ':');
            if (p) {
                p++;
                while (isspace((unsigned char)*p)) p++;
                p[strcspn(p, "\r\n")] = '\0';
                for (char *c = p; *c; c++) if (*c == ',') *c = ' '; /* keep the CSV valid */
                snprintf(buf, n, "%s", p);
            }
            break;
        }
    }
    fclose(f);
}

void path_basename(const char *path, char *buf, size_t n) {
    size_t len = strlen(path);
    while (len > 1 && path[len - 1] == '/') len--;
    size_t start = len;
    while (start > 0 && path[start - 1] != '/') start--;
    snprintf(buf, n, "%.*s", (int)(len - start), path + start);
}
