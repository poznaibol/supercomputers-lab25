#!/usr/bin/env python3
import cmath
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory


ATOL = RTOL = 1e-10


def reference(x):
    n = len(x)
    result = []
    for k in range(n):
        terms = [z * cmath.exp(-2j * math.pi * k * j / n) for j, z in enumerate(x)]
        result.append(complex(math.fsum(t.real for t in terms),
                              math.fsum(t.imag for t in terms)))
    return result


def cases():
    yield "single", [2-3j], [2-3j], (4,)
    yield "zeros", [0j] * 7, [0j] * 7, (3,)
    yield "constant", [1+2j] * 8, [8+16j] + [0j] * 7, (4,)
    pulse = [0j] * 11
    pulse[2] = 1
    yield "pulse", pulse, [cmath.exp(-4j * math.pi * k / 11) for k in range(11)], (3,)

    tone = [cmath.exp(2j * math.pi * 3 * j / 16) for j in range(16)]
    yield "tone", tone, [16 if k == 3 else 0 for k in range(16)], (4,)
    wave = [math.cos(2 * math.pi * 2 * j / 15) for j in range(15)]
    yield "cosine", wave, [7.5 if k in (2, 13) else 0 for k in range(15)], (3,)

    rng = random.Random(25)
    for n, counts in [(31, (1, 3, 4)), (128, (1,))]:
        x = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
        yield "random", x, reference(x), counts


def check(output, expected):
    rows = output.read_text().splitlines()
    if len(rows) != len(expected):
        raise ValueError(f"получено строк {len(rows)}, ожидалось {len(expected)}")
    max_error = 0.0
    for k, (row, ref) in enumerate(zip(rows, expected)):
        re, im = map(float, row.split())
        value = complex(re, im)
        for actual, target in ((re, ref.real), (im, ref.imag)):
            if not math.isfinite(actual) or abs(actual - target) > ATOL + RTOL * abs(target):
                raise ValueError(f"X[{k}] = {value}, ожидалось {ref}")
        max_error = max(max_error, abs(value - ref))
    return max_error


def main():
    mpi = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
    programs = {
        "pthreads": ["bin/pthreads", "{p}"],
        "openmp": ["bin/openmp", "{p}"],
        "c_mpi": mpi + ["-np", "{p}", "bin/mpi"],
        "py_mpi": mpi + ["-np", "{p}", "python3", "src/mpi.py"],
    }
    tests = list(cases())
    total = 0
    print(f"atol={ATOL:g} rtol={RTOL:g}  P=1,3,4  N=1,7,8,11,15,16,31,128", flush=True)
    # Локальный /tmp не виден другим узлам MPI.
    with TemporaryDirectory(dir=".") as tmp:
        source = Path(tmp) / "input.txt"
        output = Path(tmp) / "output.txt"
        for name, args in programs.items():
            errors = []
            for label, x, expected, counts in tests:
                source.write_text(f"{len(x)}\n" + "".join(
                    f"{z.real:.17g} {z.imag:.17g}\n" for z in x))
                for p in counts:
                    if output.exists():
                        output.unlink()
                    cmd = [str(p) if a == "{p}" else a for a in args]
                    try:
                        subprocess.run(cmd + [str(source), str(output)], check=True,
                                       stdout=subprocess.DEVNULL, timeout=120)
                        errors.append(check(output, expected))
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        print(f"FAIL {name} {label} N={len(x)} P={p}  {exc}", file=sys.stderr)
                        return 1
            total += len(errors)
            print(f"PASS {name:8}  {len(errors)} tests  max |X - ref| = {max(errors):.3e}",
                  flush=True)
    print(f"PASS {total} tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
