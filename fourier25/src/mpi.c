#include <mpi.h>
#define DFT_MPI
#include "dft.h"

static void run(MPI_Comm comm, int n, cpx *x, const cpx *w, cpx *y, const cpx *ref, int bench) {
    int p, rank;
    MPI_Comm_size(comm, &p);
    MPI_Comm_rank(comm, &rank);
    int *counts = allocate(p, sizeof *counts);
    int *starts = allocate(p, sizeof *starts);
    for (int r = 0; r < p; r++) {
        starts[r] = offset(n, p, r);
        counts[r] = offset(n, p, r+1) - starts[r];
    }
    cpx *local = allocate(counts[rank], sizeof *local);
    double t[3], worst = 0;
    for (int r = bench ? -1 : 0; r < (bench ? 3 : 1); r++) {
        MPI_Barrier(comm);
        double start = MPI_Wtime();
        MPI_Bcast(x, n, MPI_C_DOUBLE_COMPLEX, 0, comm);
        for (int j = 0; j < counts[rank]; ++j)
            local[j] = coefficient(x, w, n, starts[rank] + j);
        MPI_Gatherv(local, counts[rank], MPI_C_DOUBLE_COMPLEX,
                    y, counts, starts, MPI_C_DOUBLE_COMPLEX, 0, comm);
        double dt = MPI_Wtime() - start;
        if (bench) {
            double slowest;
            MPI_Reduce(&dt, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
            if (!rank) {
                if (r >= 0) t[r] = slowest;
                worst = fmax(worst, check_spectrum(n, y, ref));
            }
        }
    }
    if (bench && !rank) report("mpi_c", p, n, t, worst);
    free(local);
    free(starts);
    free(counts);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm world = MPI_COMM_WORLD;
    int rank, size;
    MPI_Comm_rank(world, &rank);
    MPI_Comm_size(world, &size);
    int bench = argc >= 2 && !strcmp(argv[1], "--bench");
    if (argc != 3 + bench) fail("Usage: mpi [--bench] input output_or_reference");
    int n;
    cpx *x = NULL, *y = NULL, *ref = NULL;
    if (!rank) {
        x = read_data(argv[1 + bench], &n);
        y = allocate(n, sizeof *y);
        if (bench) {
            int m;
            ref = read_data(argv[3], &m);
            if (m != n) fail("Reference length mismatch");
        }
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, world);
    if (rank) x = allocate(n, sizeof *x);
    cpx *w = make_roots(n);
    if (bench) {
        char host[MPI_MAX_PROCESSOR_NAME] = {0};
        char (*hosts)[MPI_MAX_PROCESSOR_NAME] = rank ? NULL : allocate(size, sizeof host);
        int len;
        MPI_Get_processor_name(host, &len);
        MPI_Gather(host, sizeof host, MPI_CHAR, hosts, sizeof host, MPI_CHAR, 0, world);
        if (!rank) {
            fprintf(stderr, "host_c,%d", size);
            for (int r = 0; r < size; r++) fprintf(stderr, ",%s", hosts[r]);
            fputc('\n', stderr);
        }
        free(hosts);
    }
    run(world, n, x, w, y, ref, bench);
    if (!bench && !rank) save(argv[2], n, y);
    free(ref);
    free(y);
    free(w);
    free(x);
    MPI_Finalize();
    return 0;
}
