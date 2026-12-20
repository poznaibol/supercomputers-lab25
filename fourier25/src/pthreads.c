#include "dft.h"
#include <pthread.h>

typedef struct {
    int begin, end, n;
    const cpx *x, *w;
    cpx *y;
} Block;

static void *worker(void *arg) {
    const Block *b = arg;
    for (int k = b->begin; k < b->end; ++k)
        b->y[k] = coefficient(b->x, b->w, b->n, k);
    return NULL;
}

void transform(int p, int n, const cpx *x, const cpx *w, cpx *y) {
    pthread_t *ids = allocate(p, sizeof *ids);
    Block *blocks = allocate(p, sizeof *blocks);
    for (int r = 0; r < p; r++) {
        blocks[r] = (Block){offset(n,p,r), offset(n,p,r+1), n, x, w, y};
        if (pthread_create(&ids[r], NULL, worker, &blocks[r]))
            fail("pthread_create failed");
    }
    for (int r = 0; r < p; r++)
        if (pthread_join(ids[r], NULL)) fail("pthread_join failed");
    free(blocks);
    free(ids);
}
