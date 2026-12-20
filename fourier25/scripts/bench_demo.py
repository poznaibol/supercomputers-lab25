import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

mpi = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
out = Path("results") / os.environ["SLURM_JOB_ID"]
n = 8192
print(f"N={n}  time_sec=median of 3 runs  S=T(1)/T(P)  E=S/P", flush=True)
with tempfile.TemporaryDirectory() as tmp, (out / "demo.csv").open("w") as log:
    subprocess.run(["python3", "scripts/input.py", tmp, str(n)], check=True)
    args = ["--bench", tmp + "/input.txt", tmp + "/ref.txt"]
    print("impl,p,n,t1,t2,t3,max_err", file=log)
    for impl in ("pthreads", "mpi_c", "mpi_py", "openmp"):
        for p in (1, 2, 4, 8):
            if impl.startswith("mpi"):
                exe = ["bin/mpi"] if impl == "mpi_c" else ["python3", "src/mpi.py"]
                cmd = mpi + ["-np", str(p)] + exe
            else:
                cmd = ["bin/" + impl, str(p)]
            run = subprocess.run(cmd + args, capture_output=True, text=True)
            if run.returncode:
                sys.exit(run.stderr or f"Failed to run {impl}")
            row = run.stdout.strip()
            name, workers, size, *times = row.split(",")
            if (name, int(workers), int(size)) != (impl, p, n) or len(times) != 3:
                sys.exit("Invalid timing record")
            err = next(s.split(",")[2] for s in run.stderr.splitlines()
                       if s.startswith(f"{impl},{p},"))
            print(row, err, sep=",", file=log, flush=True)
            t = median(map(float, times))
            if p == 1:
                base = t
            speedup = base / t
            print(f"{impl:8} P={p}  time_sec={t:.6f}  S={speedup:5.2f}  "
                  f"E={speedup/p:6.1%}  max_err={float(err):.2e}", flush=True)
print(out / "demo.csv")
