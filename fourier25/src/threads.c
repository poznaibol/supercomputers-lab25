#include "dft.h"
#include <time.h>

void transform(int p, int n, const cpx *x, const cpx *w, cpx *y);

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(int argc, char **argv) {
    int bench = argc >= 3 && !strcmp(argv[2], "--bench");
    if (argc != 4 + bench) fail("Usage: program P [--bench] input output_or_reference");
    char *end;
    long p = strtol(argv[1], &end, 10);
    if (*end || p < 1 || p > INT_MAX) fail("Invalid thread count");

    int n;
    cpx *x = read_data(argv[2 + bench], &n);
    cpx *w = make_roots(n);
    cpx *y = allocate(n, sizeof *y);
    if (bench) {
        int m;
        cpx *ref = read_data(argv[4], &m);
        if (m != n) fail("Reference length mismatch");
        double t[3], worst = 0;
        for (int r = -1; r < 3; ++r) {
            double start = now();
            transform((int)p, n, x, w, y);
            double dt = now() - start;
            if (r >= 0) t[r] = dt;
            worst = fmax(worst, check_spectrum(n, y, ref));
        }
        report(IMPL, (int)p, n, t, worst);
        free(ref);
    } else {
        transform((int)p, n, x, w, y);
        save(argv[3], n, y);
    }
    free(x);
    free(w);
    free(y);
    return 0;
}
