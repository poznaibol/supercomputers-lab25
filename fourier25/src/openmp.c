#include "dft.h"
#include <omp.h>

void transform(int p, int n, const cpx *x, const cpx *w, cpx *y) {
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(p) default(none) shared(p,n,x,w,y)
    {
        if (omp_get_num_threads() != p) fail("Unexpected OpenMP team size");
        #pragma omp for schedule(static)
        for (int k = 0; k < n; ++k)
            y[k] = coefficient(x, w, n, k);
    }
}
