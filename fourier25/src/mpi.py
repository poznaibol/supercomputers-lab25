import sys

import numpy as np
from mpi4py import MPI


def read_data(path):
    with open(path) as source:
        n = int(source.readline())
        data = np.loadtxt(source, ndmin=2, comments=None)
    if not 0 < n <= 2**31-1 or data.shape != (n, 2) or not np.isfinite(data).all():
        raise ValueError("Expected N finite pairs of numbers")
    return data[:, 0] + 1j * data[:, 1]


def run(comm, x, indices, roots, reference, bench):
    n = len(x)
    rank, p = comm.rank, comm.size
    counts = [n // p + (r < n % p) for r in range(p)]
    starts = [r * (n // p) + min(r, n % p) for r in range(p)]
    local = np.empty(counts[rank], dtype=np.complex128)
    result = np.empty_like(x) if rank == 0 else None
    recv = [result, counts, starts, MPI.C_DOUBLE_COMPLEX] if rank == 0 else None
    worst = 0.0
    times = []
    for repeat in (range(-1, 3) if bench else range(1)):
        comm.Barrier()
        start = MPI.Wtime()
        comm.Bcast(x, root=0)
        for j in range(counts[rank]):
            k = starts[rank] + j
            # np.dot не сопрягает первый аргумент.
            local[j] = np.dot(x, roots[(k * indices) % n])
        comm.Gatherv(local, recv, root=0)
        elapsed = MPI.Wtime() - start
        if bench:
            seconds = comm.reduce(elapsed, op=MPI.MAX, root=0)
            if rank == 0:
                if repeat >= 0:
                    times.append(f"{seconds:.9f}")
                error = np.abs(result - reference)
                if not np.all(error <= 1e-8 + 1e-10 * np.abs(reference)):
                    raise ValueError("Spectrum differs from FFT reference")
                worst = max(worst, error.max())
    if bench and rank == 0:
        print("mpi_py", p, n, *times, sep=",", flush=True)
        print(f"mpi_py,{p},{worst:.6e}", file=sys.stderr, flush=True)
    return result


def main(args):
    world = MPI.COMM_WORLD
    bench = args[:1] == ["--bench"]
    if bench:
        args = args[1:]
    if len(args) != 2:
        raise ValueError("Usage: mpi.py [--bench] input output_or_reference")
    x = ref = None
    if world.rank == 0:
        x = read_data(args[0])
        if bench:
            ref = read_data(args[1])
            if len(x) != len(ref):
                raise ValueError("Reference length mismatch")
    n = world.bcast(len(x) if world.rank == 0 else None, root=0)
    if world.rank:
        x = np.empty(n, dtype=np.complex128)
    indices = np.arange(n, dtype=np.int64)
    roots = np.exp((-2j * np.pi / n) * indices)
    if bench:
        hosts = world.gather(MPI.Get_processor_name(), root=0)
        if world.rank == 0:
            print("host_py", world.size, *hosts, sep=",", file=sys.stderr, flush=True)
    result = run(world, x, indices, roots, ref, bench)
    if not bench and world.rank == 0:
        np.savetxt(args[1], np.column_stack([result.real, result.imag]), fmt="%.17g")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as err:
        print(err, file=sys.stderr, flush=True)
        MPI.COMM_WORLD.Abort(1)
