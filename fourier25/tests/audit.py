import argparse
import cmath
import csv
import math
from pathlib import Path
import re
import sys


ROOT = Path("results")
LIMITS = {"pthreads": 48, "openmp": 48, "mpi_c": 112, "mpi_py": 112}
KEYS = {(name, p) for name, limit in LIMITS.items() for p in range(1, limit + 1)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path, header=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        if header:
            require(next(reader, []) == header.split(), f"{path}: заголовок")
        yield from reader


def demo_and_tests(demo, tests):
    log = (tests / "tests.txt").read_text(encoding="utf-8").splitlines()
    require(len(log) == 6 and log[-1] == "PASS 40 tests", "Нет итога по 40 тестам")
    for line, name in zip(log[1:5], ("pthreads", "openmp", "c_mpi", "py_mpi")):
        match = re.fullmatch(rf"PASS {name}\s+10 tests\s+max \|X - ref\| = (\S+)", line)
        require(match and 0 <= float(match[1]) < math.inf, f"Тесты {name}")
    print("PASS  Журнал тестов, 4 программы по 10 проверок")

    def read(name):
        lines = (demo / name).read_text(encoding="utf-8").splitlines()
        if name == "signal.txt":
            require(lines and lines.pop(0) == "64", name)
        require(len(lines) == 64, f"{name}: число строк")
        return [complex(float(a), float(b)) for a, b in (s.split() for s in lines)]

    x = read("signal.txt")
    for j, z in enumerate(x):
        angle = 2j * math.pi * j / 64
        target = cmath.exp(3 * angle) + 0.25 * cmath.exp(11 * angle)
        require(abs(z - target) <= 1e-10, f"signal.txt: x[{j}]")
    direct = [sum(z * cmath.exp(-2j * math.pi * j * k / 64) for j, z in enumerate(x))
              for k in range(64)]
    for name in ("pth.txt", "omp.txt", "mpi.txt", "py.txt"):
        for k, z in enumerate(read(name)):
            target = {3: 64, 11: 16}.get(k, 0)
            require(abs(z - direct[k]) <= 1e-10 and abs(z - target) <= 1e-10,
                    f"{name}: X[{k}]")
    print("PASS  Демонстрация, 64 отсчёта и 4 x 64 коэффициента по формуле и аналитически")


def audit(args):
    demo_and_tests(ROOT / args.demo, ROOT / args.tests)
    times, errors, nodes, signatures = {}, {}, {}, set()
    for job, names, host in [(args.threads, ("pthreads", "openmp"), None),
                             (args.mpi_c, ("mpi_c",), "host_c"),
                             (args.mpi_py, ("mpi_py",), "host_py")]:
        folder = ROOT / job
        hashes = (folder / "inputs.sha256").read_text(encoding="ascii").splitlines()
        require(len(hashes) == 2 and all(re.fullmatch(r"[0-9a-f]{64}  " + name + r"\.txt", s)
                for s, name in zip(hashes, ("input", "ref"))), f"{folder}: inputs.sha256")
        signatures.add(tuple(hashes))
        for name, p, n, *values in rows(folder / "data.csv"):
            key = name, int(p)
            t = list(map(float, values))
            require(name in names and key not in times and int(n) == args.n and len(t) == 3
                    and all(0 < v < math.inf for v in t), f"{folder}: измерение {key}")
            times[key] = t
        for name, p, *values in rows(folder / "check.log"):
            p = int(p)
            if name == host:
                key = names[0], p
                require(key in KEYS and key not in nodes and len(values) == p
                        and all(s.strip() for s in values), f"{folder}: узлы {key}")
                nodes[key] = values
            else:
                key = name, p
                require(name in names and key not in errors and len(values) == 1
                        and 0 <= float(values[0]) < math.inf, f"{folder}: ошибка спектра {key}")
                errors[key] = float(values[0])
    require(len(signatures) == 1, "Разные контрольные суммы сигнала или эталона")
    require(times.keys() == errors.keys() == KEYS, "Неполное покрытие или лишние точки")
    print(f"PASS  Суммы SHA-256 совпали, N={args.n}, 320 точек, 960 измерений, "
          f"максимальная ошибка {max(errors.values()):.6g}")

    for impl in ("mpi_c", "mpi_py"):
        full = nodes.get((impl, 112), [])
        require(len(set(full)) == 3 and all(s == full[48 * (i // 48)] for i, s in enumerate(full)),
                f"{impl}: ожидалось размещение 48 + 48 + 16")
        for p in range(1, 113):
            require(nodes.get((impl, p)) == full[:p], f"{impl}: размещение при P={p}")
    ranks = {(p, r) for p in range(1, 113) for r in range(p)}
    for p, r, c, py in rows(ROOT / "placement.csv", "p rank mpi_c mpi_py"):
        p, r = int(p), int(r)
        require((p, r) in ranks and c == nodes["mpi_c", p][r] and py == nodes["mpi_py", p][r],
                f"placement.csv: P={p}, rank={r}")
        ranks.remove((p, r))
    require(not ranks, "placement.csv: отсутствуют ранги")
    print("PASS  Размещение MPI, 6328 пар P и rank, по 48 + 48 + 16 процессов")

    med = {k: sorted(t)[1] for k, t in times.items()}
    for file, columns in [("timings.csv", "t1 t2 t3 max_abs_error"),
                          ("summary.csv", "median_s speedup efficiency_pct")]:
        pending = KEYS.copy()
        for name, p, n, *values in rows(ROOT / file, "impl p n " + columns):
            key = name, int(p)
            require(key in pending and int(n) == args.n, f"{file}: {key}, N={n}")
            pending.remove(key)
            if file == "timings.csv":
                target = times[key] + [errors[key]]
            else:
                speed = med[name, 1] / med[key]
                target = [med[key], float(f"{speed:.9g}"), float(f"{100*speed/int(p):.9g}")]
            require(list(map(float, values)) == target, f"{file}: расхождение {key}")
        require(not pending, f"{file}: отсутствует {len(pending)} точек")
        print(f"PASS  {file}, сверены 320 строк и все поля")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Проверка результатов ДПФ на Cascade")
    for opt, job in zip(("threads", "mpi-c", "mpi-py", "tests", "demo"),
                        ("9653434", "9653433", "9653432", "9655632", "9655722")):
        parser.add_argument("--" + opt, default=job, metavar="ID", help=f"Slurm ID, обычно {job}")
    parser.add_argument("--n", default=20000, type=int, help="длина измерительного сигнала")
    try:
        audit(parser.parse_args())
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        sys.exit(f"FAIL  {exc}")
