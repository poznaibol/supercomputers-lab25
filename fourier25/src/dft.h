#ifndef DFT_H
#define DFT_H

#include <complex.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef double complex cpx;

static inline void fail(const char *msg) {
    fprintf(stderr, "%s\n", msg);
#ifdef DFT_MPI
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
    exit(EXIT_FAILURE);
}

static inline void *allocate(size_t count, size_t bytes) {
    void *ptr = calloc(count ? count : 1, bytes);
    if (!ptr) fail("Allocation failed");
    return ptr;
}

static inline cpx *read_data(const char *path, int *n) {
    FILE *f = fopen(path, "r");
    long len;
    if (!f || fscanf(f, "%ld", &len) != 1 || len < 1 || len > INT_MAX)
        fail("Cannot read a positive length from input");
    *n = (int)len;
    cpx *v = allocate(*n, sizeof *v);
    for (int j = 0; j < *n; j++) {
        double re, im;
        if (fscanf(f, "%lf%lf", &re, &im) != 2 || !isfinite(re) || !isfinite(im))
            fail("Invalid sample");
        v[j] = re + I * im;
    }
    char extra;
    if (fscanf(f, " %c", &extra) == 1) fail("Unexpected data after last sample");
    fclose(f);
    return v;
}

static inline void save(const char *path, int n, const cpx *y) {
    FILE *f = fopen(path, "w");
    if (!f) fail("Cannot open output");
    for (int k = 0; k < n; k++)
        if (fprintf(f, "%.17g %.17g\n", creal(y[k]), cimag(y[k])) < 0)
            fail("Cannot write output");
    if (fclose(f)) fail("Cannot close output");
}

static inline cpx *make_roots(int n) {
    cpx *w = allocate(n, sizeof *w);
    const double step = -2.0 * acos(-1.0) / n;
    for (int j = 0; j < n; j++)
        w[j] = cos(step*j) + I * sin(step*j);
    return w;
}

/* Первые n % p блоков получают по одному дополнительному коэффициенту. */
static inline int offset(int n, int p, int r) {
    return (n / p) * r + (r < n % p ? r : n % p);
}

static inline cpx coefficient(const cpx *x, const cpx *w, int n, int k) {
    cpx sum = 0;
    unsigned phase = 0;
    for (int j = 0; j < n; ++j) {
        sum += x[j] * w[phase];
        /* Следующий индекс равен (j + 1) * k mod n. */
        phase += (unsigned)k;
        if (phase >= (unsigned)n) phase -= (unsigned)n;
    }
    return sum;
}

static inline double check_spectrum(int n, const cpx *y, const cpx *ref) {
    double worst = 0;
    for (int k = 0; k < n; ++k) {
        double e = cabs(y[k] - ref[k]);
        if (!isfinite(e) || e > 1e-8 + 1e-10 * cabs(ref[k]))
            fail("Spectrum differs from FFT reference");
        if (e > worst) worst = e;
    }
    return worst;
}

static inline void report(const char *name, int p, int n, const double *t, double err) {
    printf("%s,%d,%d,%.9f,%.9f,%.9f\n", name, p, n, t[0], t[1], t[2]);
    fflush(stdout);
    fprintf(stderr, "%s,%d,%.6e\n", name, p, err);
}
#endif
