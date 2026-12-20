import csv
import math
import sys
from pathlib import Path

out = Path("results")
if len(sys.argv) != 4 or not all(s.isdecimal() for s in sys.argv[1:]):
    sys.exit("Usage: python3 scripts/collect.py THREAD_JOB_ID C_MPI_JOB_ID PY_MPI_JOB_ID")
threads, c_job, py_job = (out / value for value in sys.argv[1:])
names = {"pthreads": 48, "openmp": 48, "mpi_c": 112, "mpi_py": 112}
expected = [(impl, p) for impl, size in names.items() for p in range(1, size + 1)]
measurements = {}
errors = {}
hosts = {}
lengths = set()
hashes = set()
for job, allowed in [(threads, {"openmp", "pthreads"}), (c_job, {"mpi_c"}), (py_job, {"mpi_py"})]:
    signature = (job / "inputs.sha256").read_text().strip()
    if len(signature.splitlines()) != 2:
        sys.exit(f"Missing input or reference hash in {job}")
    hashes.add(signature)
    with (job / "data.csv").open() as file:
        for impl, p, n, a, b, c in csv.reader(file):
            key = impl, int(p)
            if impl not in allowed or key in measurements or not all(0 < float(t) < math.inf for t in [a, b, c]):
                sys.exit(f"Invalid measurement {key}")
            measurements[key] = [n, a, b, c]
            lengths.add(int(n))
    with (job / "check.log").open() as file:
        for row in csv.reader(file):
            if not row:
                continue
            if row[0] in names:
                name, p, value = row
                key = name, int(p)
                if name not in allowed or key in errors or not 0 <= float(value) < math.inf:
                    sys.exit(f"Invalid error {key}")
                errors[key] = value
            elif row[0] in ("host_c", "host_py"):
                label, p, *nodes = row
                key = label, int(p)
                if key in hosts or len(nodes) != int(p) or not all(nodes):
                    sys.exit(f"Invalid placement {key}")
                hosts[key] = nodes
if len(hashes) != 1:
    sys.exit("Different inputs or FFT references across jobs")
if set(measurements) != set(expected) or set(errors) != set(expected) or len(lengths) != 1:
    sys.exit("Need 320 unique timings and error records for the same N")
if set(hosts) != {(label, p) for p in range(1, 113) for label in ("host_c", "host_py")}:
    sys.exit("Missing rank information")
with (out / "placement.csv").open("w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["p", "rank", "mpi_c", "mpi_py"])
    for p in range(1, 113):
        for r in range(p):
            writer.writerow([p, r, hosts["host_c", p][r], hosts["host_py", p][r]])
with (out / "timings.csv").open("w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["impl", "p", "n", "t1", "t2", "t3", "max_abs_error"])
    for key in expected:
        writer.writerow([*key, *measurements[key], errors[key]])
print(f"PASS {len(expected)} configurations, N={lengths.pop()}, max error {max(map(float, errors.values())):.3e}")
