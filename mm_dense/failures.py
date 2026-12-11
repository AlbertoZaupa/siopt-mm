import argparse
import sys
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mm_dense.main import (  # noqa: E402
    DATA_DIR,
    EPS,
    RESULTS_DIR,
    WARMUP_ITER,
    eps2str,
    load_problem,
    run_problem,
    solvers,
)


SUPPORTED_SOLVER_KEYS = ["admm", "admm_simple", "osqp", "qpalm", "daqp"]
RUNS_PER_PROBLEM = 1
TIMEOUT_SECONDS = 5 * 60
MAX_ITER = 1000000000
OUTPUT_PATH = RESULTS_DIR / "failures_extended.txt"


def read_failure_file(solver_name, results_dir):
    failure_path = results_dir / f"{solver_name}_failures.txt"
    if not failure_path.exists():
        return []

    problems = []
    with open(failure_path) as f:
        for line in f:
            problem = line.partition(",")[0].strip()
            if problem:
                problems.append(problem)
    return problems


def read_stats_failures(solver_name, results_dir):
    stats_path = results_dir / f"{solver_name}_stats_{eps2str[EPS]}.npz"
    if not stats_path.exists():
        return []

    with np.load(stats_path) as data:
        problems = data["problems"]
        solved = data["solved"]
        return [str(problem) for problem, ok in zip(problems, solved) if not ok]


def failed_problems(solver_name, results_dir):
    problems = read_failure_file(solver_name, results_dir)
    if problems:
        return problems
    return read_stats_failures(solver_name, results_dir)


def format_summary(summary):
    return (
        f"{summary['problem']}, status = {summary['status']}, "
        f"pr = {summary['pr']:.3e}, dr = {summary['dr']:.3e}, "
        f"iter = {summary['iter']}, solve_time = {summary['time_median']:.3e} s"
    )


def run_extended_failures(solver_keys=SUPPORTED_SOLVER_KEYS, timeout_seconds=TIMEOUT_SECONDS,
                          max_iter=MAX_ITER, output_path=OUTPUT_PATH):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    solver_keys = list(solver_keys)
    output_lines = [
        "Extended failure rerun",
        f"solvers = {', '.join(solver_keys)}",
        f"timeout_seconds = {timeout_seconds:g}",
        f"max_iter = {max_iter}",
        "",
    ]
    print(
        "Running extended failure rerun for "
        f"{', '.join(solver_keys)} with cutoff {timeout_seconds:g}s."
    )

    for solver_key in solver_keys:
        solve_handle, solver_name = solvers[solver_key]
        problems = failed_problems(solver_name, RESULTS_DIR)
        output_lines.append(f"{solver_name}:")

        if not problems:
            output_lines.append("  no failed problems to rerun")
            output_lines.append("")
            continue

        solved = []
        still_failed = []
        print(f"\n=== {solver_name}: {len(problems)} failed problems ===")

        for problem_name in problems:
            path = DATA_DIR / f"{problem_name}.mat"
            if not path.exists():
                still_failed.append(
                    {
                        "problem": problem_name,
                        "status": "missing problem file",
                        "pr": np.nan,
                        "dr": np.nan,
                        "iter": np.nan,
                        "time_median": np.nan,
                        "solved": False,
                    }
                )
                continue

            H, g, G, a, b = load_problem(path)
            print(problem_name)
            summary = run_problem(
                solve_handle,
                problem_name,
                H,
                g,
                G,
                a,
                b,
                runs=RUNS_PER_PROBLEM,
                timeout_seconds=timeout_seconds,
                max_iter=max_iter,
                warmup_iter=WARMUP_ITER,
            )

            if summary["solved"]:
                solved.append(summary)
            else:
                still_failed.append(summary)

        output_lines.append("  solved with extended cutoff:")
        if solved:
            output_lines.extend(f"    {format_summary(summary)}" for summary in solved)
        else:
            output_lines.append("    none")

        output_lines.append("  still not solved:")
        if still_failed:
            output_lines.extend(f"    {format_summary(summary)}" for summary in still_failed)
        else:
            output_lines.append("    none")
        output_lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(output_lines))
        f.write("\n")
    print(f"Wrote {output_path}.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rerun failed dense Maros-Meszaros QP benchmark cases."
    )
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=SUPPORTED_SOLVER_KEYS,
        default=SUPPORTED_SOLVER_KEYS,
        help="Benchmark solver keys to rerun.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=TIMEOUT_SECONDS,
        help="Extended runtime cutoff in seconds.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=MAX_ITER,
        help="Extended maximum iteration limit.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Combined extended failure report path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_extended_failures(
        solver_keys=args.solvers,
        timeout_seconds=args.timeout,
        max_iter=args.max_iter,
        output_path=args.output,
    )
