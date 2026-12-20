import csv
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter


OUT = Path("results")
GROUPS = (
    ("Число потоков", 48, ("pthreads", "openmp")),
    ("Число процессов", 112, ("mpi_c", "mpi_py")),
)
STYLE = {
    "pthreads": ("C  /  pthreads", "#007678", "o"),
    "openmp": ("C  /  OpenMP", "#d05b15", "s"),
    "mpi_c": ("C  /  MPI", "#1655ba", "o"),
    "mpi_py": ("Python  /  MPI", "#983b86", "s"),
}


def read_times(path):
    expected = {(impl, p) for _, limit, pair in GROUPS
                for impl in pair for p in range(1, limit + 1)}
    times = {}
    n = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            try:
                key = (row["impl"], int(row["p"]))
                length = int(row["n"])
                repeats = [float(row[col]) for col in ("t1", "t2", "t3")]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Ошибка формата в строке {reader.line_num}") from exc
            if key not in expected or key in times:
                raise ValueError(f"Лишнее или повторное измерение {key}")
            if length <= 0 or n not in (None, length):
                raise ValueError(f"Некорректная или неодинаковая длина сигнала для {key}")
            if not all(math.isfinite(t) and t > 0 for t in repeats):
                raise ValueError(f"Некорректное время для {key}")
            n = length
            times[key] = median(repeats)
    missing = expected.difference(times)
    if missing:
        raise ValueError(f"Пропущено измерений {len(missing)}, в том числе {min(missing)}")
    return n, times


def summarize(n, times):
    series = {impl: [] for impl in STYLE}
    with (OUT / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["impl", "p", "n", "median_s", "speedup", "efficiency_pct"])
        for _, limit, pair in GROUPS:
            for impl in pair:
                for p in range(1, limit + 1):
                    t = times[impl, p]
                    speedup = times[impl, 1] / t
                    efficiency = 100 * speedup / p
                    writer.writerow([impl, p, n, t, f"{speedup:.9g}", f"{efficiency:.9g}"])
                    series[impl].append((1000 * t, speedup, efficiency))
    return series


def plot(n, series, metrics, title, filename):
    single = len(metrics) == 1
    fig, axes = plt.subplots(len(metrics), 2, squeeze=False, sharex="col",
                             figsize=(13, 5.4 if single else 8.2))
    fig.subplots_adjust(left=.086, right=.98, top=.72 if single else .81,
                        bottom=.155 if single else .10, wspace=.22, hspace=.17)
    fig.text(.035, .95, title, va="top", fontsize=19, weight="bold")
    subtitle = f"N = {n:,}".replace(",", " ") + "    ·    "
    subtitle += ("Медиана трёх измерений    ·    Логарифмическая шкала времени"
                 if single else "Ускорение относительно одного потока или процесса той же реализации")
    fig.text(.035, .95 - .066 * 5.4 / fig.get_figheight(), subtitle, va="top",
             color="#51677e", fontsize=11)
    for col, (xlabel, limit, pair) in enumerate(GROUPS):
        step = 8 if limit == 48 else 16
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce4ec", linewidth=.8)
            ax.set_xticks([1] + list(range(step, limit + 1, step)))
            ax.set_xlim(1 - step * .12, limit + step * .12)
            ax.set_ylabel(ylabel, labelpad=7)
            if col == 1:
                for p in (48.5, 96.5):
                    ax.axvline(p, color="#9bacc1", ls=":", lw=1.3)
            if metric == 0:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                if metric == 2:
                    ax.axhline(100, ls="--", color="#76899a", lw=1.2)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
            for impl in pair:
                label, color, marker = STYLE[impl]
                ax.plot(range(1, limit + 1), [v[metric] for v in series[impl]],
                        label=label, color=color, lw=1.85, marker=marker, ms=5,
                        markevery=[0] + list(range(step // 2 - 1, limit, step // 2)),
                        markeredgecolor="white", markeredgewidth=.7)
            if metric != 0:
                ax.set_ylim(bottom=0)
        axes[0, col].legend(loc="lower center", bbox_to_anchor=(.5, 1.01),
                            ncol=2, frameon=False, borderaxespad=0)
        axes[-1, col].set_xlabel(xlabel, labelpad=8)
    fig.savefig(OUT / filename, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "#162c43", "axes.labelcolor": "#162c43",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bdcad9", "xtick.color": "#465a70",
                         "ytick.color": "#465a70", "ytick.major.size": 0})
    length, measurements = read_times(OUT / "timings.csv")
    data = summarize(length, measurements)
    plot(length, data, [(0, "Время, мс")], "Время вычисления ДПФ", "time.png")
    plot(length, data, [(1, "Ускорение, раз"), (2, "Эффективность, %")],
         "Ускорение и эффективность", "scaling.png")
