import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = BASE_DIR / "plots"
EPS_STR = "1e_9"
STATS_SUFFIX = f"_stats_{EPS_STR}.npz"
RT_SUFFIX = f"_rt_{EPS_STR}.npz"
LEGACY_RT_SUFFIX = "_rt.npz"
RUNTIME_CUTOFF = 30.0
DEFAULT_SOLVERS = ["admm", "osqp", "qpalm", "daqp" ]
PSI_COMPARISON_SOLVERS = ["admm", "admm_simple"]

SOLVER_LABELS = {
    "admm": r"$\Psi_1$",
    "admm_simple": r"$\Psi_2$",
    "osqp": "OSQP",
    "qpalm": "QPALM",
    "daqp": "DAQP",
}

SOLVER_STYLES = {
    "admm": {"color": "#0072B2", "linestyle": "-"},
    "admm_simple": {"color": "#56B4E9", "linestyle": (0, (10, 3))},
    "osqp": {"color": "#D55E00", "linestyle": "-."},
    "qpalm": {"color": "#009E73", "linestyle": ":"},
    "daqp": {"color": "#E69F00", "linestyle": "--"},
}


def clean_runtimes(runtimes, cutoff):
    runtimes = np.asarray(runtimes, dtype=float).ravel()
    runtimes = runtimes[np.isfinite(runtimes)]
    runtimes = runtimes[runtimes > 0.0]
    return np.sort(runtimes[runtimes <= cutoff])


def load_median_runtimes(path, cutoff):
    with np.load(path) as data:
        if "time_median" not in data or "solved" not in data:
            raise ValueError(f"{path} must contain 'time_median' and 'solved'.")

        solved = np.asarray(data["solved"], dtype=bool).ravel()
        runtimes = np.asarray(data["time_median"], dtype=float).ravel()

    if solved.shape != runtimes.shape:
        raise ValueError(f"{path} has mismatched 'solved' and 'time_median' arrays.")

    return clean_runtimes(runtimes[solved], cutoff)


def load_legacy_runtimes(path, cutoff):
    with np.load(path) as data:
        if len(data.files) != 1:
            raise ValueError(f"{path} must contain exactly one array.")

        runtimes = np.asarray(data[data.files[0]], dtype=float).ravel()
    return clean_runtimes(runtimes, cutoff)


def load_solver_runtimes(results_dir, solvers, cutoff):
    solver_runtimes = {}
    for solver_name in solvers:
        stats_path = results_dir / f"{solver_name}{STATS_SUFFIX}"
        rt_path = results_dir / f"{solver_name}{RT_SUFFIX}"
        legacy_rt_path = results_dir / f"{solver_name}{LEGACY_RT_SUFFIX}"

        if stats_path.exists():
            solver_runtimes[solver_name] = load_median_runtimes(stats_path, cutoff)
            print(f"{solver_name}: loaded median runtimes from {stats_path.name}.")
        elif rt_path.exists():
            solver_runtimes[solver_name] = load_legacy_runtimes(rt_path, cutoff)
            print(f"{solver_name}: loaded runtimes from {rt_path.name}.")
        elif legacy_rt_path.exists():
            solver_runtimes[solver_name] = load_legacy_runtimes(legacy_rt_path, cutoff)
            print(f"{solver_name}: loaded runtimes from {legacy_rt_path.name}.")
        else:
            print(f"{solver_name}: no result file found.")

    return solver_runtimes


def plot_runtime_profiles(solver_runtimes, cutoff, title, output_path):
    fig, ax = plt.subplots(figsize=(8, 5))

    nonempty_runtimes = [
        runtimes for runtimes in solver_runtimes.values() if runtimes.size > 0
    ]
    if not nonempty_runtimes:
        raise ValueError(f"No runtimes were below the {cutoff:g}s cutoff.")

    log_x_min = min(np.log10(runtimes[0]) for runtimes in nonempty_runtimes)
    log_x_max = max(np.log10(runtimes[-1]) for runtimes in nonempty_runtimes)

    for solver_name, runtimes in solver_runtimes.items():
        if runtimes.size == 0:
            continue
        log_runtimes = np.log10(runtimes)
        solved = np.arange(1, runtimes.size + 1, dtype=int)
        print(f"{solver_name} solved {runtimes.size} problems.")

        if log_runtimes[0] > log_x_min:
            log_runtimes = np.insert(log_runtimes, 0, log_x_min)
            solved = np.insert(solved, 0, 0)
        if log_runtimes[-1] < log_x_max:
            log_runtimes = np.append(log_runtimes, log_x_max)
            solved = np.append(solved, solved[-1])

        ax.plot(
            log_runtimes,
            solved,
            linewidth=2.5,
            label=SOLVER_LABELS.get(solver_name, solver_name),
            **SOLVER_STYLES[solver_name],
        )

    ax.set_xlabel("log10(runtime [s])", fontsize=12)
    ax.set_ylabel("number of problems solved", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, linestyle=":", linewidth=0.8)
    ax.legend(fontsize=10)
    fig.tight_layout()

    output_path.parent.mkdir(exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot dense Maros-Meszaros runtime profiles from median runtimes."
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=sorted(SOLVER_LABELS),
        default=None,
        help="Solvers to include. Defaults to all benchmark solvers.",
    )
    parser.add_argument(
        "--psi-comparison",
        action="store_true",
        help="Plot only the two ADMM update rules.",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=RUNTIME_CUTOFF,
        help="Runtime cutoff in seconds for the plotted profile.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    solvers = (
        args.solvers
        if args.solvers is not None
        else PSI_COMPARISON_SOLVERS if args.psi_comparison else DEFAULT_SOLVERS
    )
    output_path = args.output
    if output_path is None:
        filename = (
            f"psi_comparison_{EPS_STR}.png"
            if args.psi_comparison
            else f"runtime_profile_{EPS_STR}.png"
        )
        output_path = PLOTS_DIR / filename

    if not RESULTS_DIR.exists():
        raise FileNotFoundError(f"No results directory found at {RESULTS_DIR}.")

    solver_runtimes = load_solver_runtimes(RESULTS_DIR, solvers, args.cutoff)
    title = (
        "Maros Meszaros, comparing update rules"
        if args.psi_comparison
        else "Maros Meszaros problem set"
    )
    plot_runtime_profiles(solver_runtimes, args.cutoff, title, output_path)
    print(f"Saved {output_path}.")


if __name__ == "__main__":
    main()
