import argparse
import csv
import multiprocessing as mp
import traceback
from pathlib import Path
from time import perf_counter

import daqp
import numpy as np
from avisolver.admm import solve_qp
from benchmarks.utils import *
from scipy.io import loadmat
from scipy.sparse import csc_matrix


SAVE = True
MAX_ITER = 1000000000
TIMEOUT_SECONDS = 30
RUNS_PER_PROBLEM = 1
WARMUP_ITER = 0
EPS = 1e-9
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
eps2str = {
    1e-6: "1e_6",
    1e-9: "1e_9",
}


def admm_solve(H, g, G, a, b, max_iter=MAX_ITER, update_rule="rb"):
    G, d, e = ruiz_equilibration(G)
    H, g, a, b = scale_problem(H, g, a, b, d, e)
    # Passing e and d makes solve_qp return w and y in original coordinates.
    res = solve_qp(H, g, G, a, b, e, d, sigma=5e-2,
                   max_iter=max_iter, eps=EPS,
                   check_freq=min(5, max_iter),
                   update_freq=min(10, max_iter),
                   update_rule=update_rule)
    if np.isnan(res["pr"]) or np.isnan(res["dr"]):
        print("Nans detected in solution")
        exit(1)
    res["solved"] = res["iter"] < max_iter
    res["status"] = "solved" if res["solved"] else "max_iter"
    return res


def admm_simple_solve(H, g, G, a, b, max_iter=MAX_ITER):
    return admm_solve(H, g, G, a, b, max_iter=max_iter, update_rule="simple")


def osqp_solve(H, g, G, a, b, max_iter=MAX_ITER):
    import osqp
    solver = osqp.OSQP()
    solver.setup(P=csc_matrix(H), q=g, A=csc_matrix(G), l=a, u=b,
                 max_iter=max_iter, eps_abs=EPS, eps_rel=0, verbose=False)
    result = solver.solve()
    res = {
        "iter": result.info.iter,
        "solve_time": result.info.solve_time,
        "pr": result.info.prim_res,
        "dr": result.info.dual_res,
        "solved": result.info.status == "solved",
        "status": result.info.status,
        "w": result.x,
        "y": result.y,
    }
    return res


def qpalm_solve(H, g, G, a, b, max_iter=MAX_ITER):
    import qpalm
    nx = H.shape[0]
    nc = G.shape[0]
    data = qpalm.Data(nx, nc)
    data.Q = H
    data.A = G
    data.q = g
    data.bmin = a
    data.bmax = b

    settings = qpalm.Settings()
    settings.eps_abs = EPS
    settings.eps_rel = 0
    settings.verbose = False
    settings.max_iter = max_iter
    solver = qpalm.Solver(data, settings)
    solver.solve()
    res = {
        "iter": solver.info.iter,
        "pr": solver.info.pri_res_norm,
        "dr": solver.info.dua_res_norm,
        "solve_time": solver.info.solve_time,
        "solved": solver.info.status == "solved",
        "status": solver.info.status,
    }
    if res["solved"]:
        res["w"] = solver.solution.x
        res["y"] = solver.solution.y
    return res


def solve_daqp(H, g, G, a, b, max_iter=MAX_ITER):
    if not hasattr(daqp, "Model"):
        raise RuntimeError(
            "DAQP Model API is required for solve-only timing. Upgrade daqp to >= 0.8."
        )

    sense = np.zeros(G.shape[0], dtype=np.int32)
    sense[np.isfinite(a) & np.isfinite(b) & np.isclose(a, b)] = 5

    solver = daqp.Model()
    solver.settings = {
        "primal_tol": EPS,
        "dual_tol": EPS,
        "iter_limit": max_iter,
        "eps_prox": 1e-5,
    }
    setup_flag, setup_time = solver.setup(H, g, G, b, a, sense)
    if setup_flag < 0:
        return {
            "iter": max_iter,
            "pr": np.nan,
            "dr": np.nan,
            "solve_time": 0.0,
            "setup_time": setup_time,
            "solved": False,
            "status": f"setup {setup_flag}",
        }

    start = perf_counter()
    x, _, exitflag, info = solver.solve()
    solve_time = perf_counter() - start

    Gx = G @ x
    upper_res = np.where(np.isfinite(b), Gx - b, 0)
    lower_res = np.where(np.isfinite(a), a - Gx, 0)
    pr = float(max(np.max(upper_res, initial=0), np.max(lower_res, initial=0)))
    dr = float(np.linalg.norm(H @ x + g + G.T @ info["lam"], ord=np.inf))
    res = {
        "iter": info["iterations"],
        "pr": pr,
        "dr": dr,
        "solve_time": solve_time,
        "setup_time": setup_time,
        "daqp_solve_time": info["solve_time"],
        "solved": exitflag == 1,
        "status": "solved" if exitflag == 1 else f"exitflag {exitflag}",
        "w": x,
        "y": info["lam"],
    }
    return res

solvers = {
    "admm": (admm_solve, "admm"),
    "admm_simple": (admm_simple_solve, "admm_simple"),
    "osqp": (osqp_solve, "osqp"),
    "qpalm": (qpalm_solve, "qpalm"),
    "daqp": (solve_daqp, "daqp"),
}

solve_handle, solver_name = solvers["admm"]


def multiprocessing_context():
    try:
        return mp.get_context("fork")
    except ValueError:
        return mp.get_context()


def failed_result(status, max_iter=MAX_ITER, timeout_seconds=TIMEOUT_SECONDS,
                  solve_time=None, error=None):
    if solve_time is None:
        solve_time = timeout_seconds

    res = {
        "iter": max_iter,
        "solve_time": solve_time,
        "pr": np.nan,
        "dr": np.nan,
        "solved": False,
        "status": status,
        "timed_out": status == "timeout",
    }
    if error is not None:
        res["error"] = error
    return res


def kkt_residuals(H, g, G, a, b, w, y):
    """Return absolute infinity-norm KKT residuals in original coordinates."""
    v = G @ w
    primal = np.max(np.abs(v - np.clip(v, a, b)), initial=0)
    stationarity = np.max(np.abs(H @ w + g + G.T @ y), initial=0)
    # The projection identity checks multiplier signs and complementarity.
    normal_cone = np.max(np.abs(v - np.clip(v + y, a, b)), initial=0)
    return float(primal), float(stationarity), float(normal_cone)


def solver_worker(conn, solve_handle, H, g, G, a, b, max_iter, warmup_iter):
    try:
        if warmup_iter > 0:
            solve_handle(H, g, G, a, b, max_iter=warmup_iter)
        res = solve_handle(H, g, G, a, b, max_iter=max_iter)
        # Send only scalar diagnostics so large solution arrays cannot fill the pipe.
        w = res.pop("w", None)
        y = res.pop("y", None)
        if res["solved"]:
            res["kkt"] = kkt_residuals(H, g, G, a, b, w, y)
        conn.send(("ok", res))
    except BaseException:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def solve_with_timeout(solve_handle, H, g, G, a, b, timeout_seconds=TIMEOUT_SECONDS,
                       max_iter=MAX_ITER, warmup_iter=WARMUP_ITER):
    ctx = multiprocessing_context()
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=solver_worker,
        args=(child_conn, solve_handle, H, g, G, a, b, max_iter, warmup_iter),
    )
    process.start()
    child_conn.close()

    process.join(timeout_seconds)
    if process.is_alive():
        process.kill()
        process.join()
        parent_conn.close()
        return failed_result("timeout", max_iter=max_iter,
                             timeout_seconds=timeout_seconds)

    if parent_conn.poll():
        status, payload = parent_conn.recv()
        parent_conn.close()
        if status == "ok":
            payload.setdefault("status", "solved" if payload.get("solved") else "max_iter")
            payload.setdefault("timed_out", False)
            return payload
        return failed_result("error", max_iter=max_iter,
                             timeout_seconds=timeout_seconds, error=payload)

    parent_conn.close()
    return failed_result(f"exitcode {process.exitcode}", max_iter=max_iter,
                         timeout_seconds=timeout_seconds)


def problem_paths(data_dir=DATA_DIR):
    return sorted(Path(data_dir).glob("*.mat"))


def load_problem(path):
    data = loadmat(path)
    H = data["P"].astype(np.float64).toarray()
    G = data["A"].astype(np.float64).toarray()
    g = data["q"].T.flatten().astype(float)
    a = data["l"].flatten().astype(float)
    b = data["u"].flatten().astype(float)

    G = np.where(G > +9e19, np.inf, G)
    G = np.where(G < -9e19, -np.inf, G)
    a = np.where(a > +9e19, np.inf, a)
    a = np.where(a < -9e19, -np.inf, a)
    b = np.where(b > +9e19, np.inf, b)
    b = np.where(b < -9e19, -np.inf, b)
    return H, g, G, a, b


def finite_times(results):
    times = [res["solve_time"] for res in results if np.isfinite(res["solve_time"])]
    return np.asarray(times, dtype=float)


def summarize_problem(problem_name, results, requested_runs):
    times = finite_times(results)
    all_requested_runs_completed = len(results) == requested_runs
    all_runs_solved = all(res.get("solved", False) for res in results)
    solved = all_requested_runs_completed and all_runs_solved
    representative = results[-1]

    if not solved:
        representative = next(
            (res for res in results if not res.get("solved", False)),
            representative,
        )

    if times.size:
        solve_time_min = float(np.min(times))
        solve_time_median = float(np.median(times))
        solve_time_max = float(np.max(times))
    else:
        solve_time_min = np.nan
        solve_time_median = np.nan
        solve_time_max = np.nan

    return {
        "problem": problem_name,
        "solved": solved,
        "status": representative.get("status", "solved" if solved else "max_iter"),
        "run_count": len(results),
        "solved_runs": sum(1 for res in results if res.get("solved", False)),
        "iter": representative.get("iter", np.nan),
        "pr": representative.get("pr", np.nan),
        "dr": representative.get("dr", np.nan),
        "time_min": solve_time_min,
        "time_median": solve_time_median,
        "time_max": solve_time_max,
    }


def run_problem(solve_handle, problem_name, H, g, G, a, b,
                runs=RUNS_PER_PROBLEM, timeout_seconds=TIMEOUT_SECONDS,
                max_iter=MAX_ITER, warmup_iter=WARMUP_ITER):
    results = []
    for run_idx in range(1, runs + 1):
        res = solve_with_timeout(
            solve_handle, H, g, G, a, b,
            timeout_seconds=timeout_seconds,
            max_iter=max_iter,
            warmup_iter=warmup_iter,
        )
        results.append(res)

        status = res.get("status", "solved" if res.get("solved") else "max_iter")
        if res.get("timed_out"):
            print(f"  run {run_idx}/{runs}: timed out after {timeout_seconds:g} s")
            break
        if res.get("error") is not None:
            print(f"  run {run_idx}/{runs}: error: {res['error'].splitlines()[-1]}")
            break

        print(
            f"  run {run_idx}/{runs}: status = {status}, "
            f"iter = {res['iter']}, solve_time = {res['solve_time']:.2e} s, "
            f"Internal residuals: pr = {res['pr']:.2e}, dr = {res['dr']:.2e}"
        )
        if res["solved"]:
            primal, stationarity, normal_cone = res["kkt"]
            print(
                f"External residuals: primal = {primal:.3e}, "
                f"stationarity = {stationarity:.3e}, normal cone = {normal_cone:.3e}"
            )

    return summarize_problem(problem_name, results, runs)


def save_solver_results(solver_name, summaries, results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    solved_summaries = [summary for summary in summaries if summary["solved"]]
    median_runtimes = np.asarray(
        [summary["time_median"] for summary in solved_summaries],
        dtype=float,
    )
    np.savez(results_dir / f"{solver_name}_rt_{eps2str[EPS]}.npz", median_runtimes)

    np.savez(
        results_dir / f"{solver_name}_stats_{eps2str[EPS]}.npz",
        problems=np.asarray([summary["problem"] for summary in summaries]),
        solved=np.asarray([summary["solved"] for summary in summaries], dtype=bool),
        status=np.asarray([summary["status"] for summary in summaries]),
        run_count=np.asarray([summary["run_count"] for summary in summaries], dtype=int),
        solved_runs=np.asarray([summary["solved_runs"] for summary in summaries], dtype=int),
        iter=np.asarray([summary["iter"] for summary in summaries], dtype=float),
        pr=np.asarray([summary["pr"] for summary in summaries], dtype=float),
        dr=np.asarray([summary["dr"] for summary in summaries], dtype=float),
        time_min=np.asarray([summary["time_min"] for summary in summaries], dtype=float),
        time_median=np.asarray([summary["time_median"] for summary in summaries], dtype=float),
        time_max=np.asarray([summary["time_max"] for summary in summaries], dtype=float),
    )

    with open(results_dir / f"{solver_name}_stats_{eps2str[EPS]}.csv",
              "w", newline="") as f:
        fieldnames = [
            "problem", "solved", "status", "run_count", "solved_runs",
            "iter", "pr", "dr", "time_min", "time_median", "time_max",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    with open(results_dir / f"{solver_name}_failures.txt", "w") as f:
        for summary in summaries:
            if summary["solved"]:
                continue
            f.writelines([
                f"{summary['problem']}, status = {summary['status']}, "
                f"pr = {summary['pr']:.3e}, "
                f"dr = {summary['dr']:.3e}\n"
            ])


def run_solver(solver_key, runs=RUNS_PER_PROBLEM, timeout_seconds=TIMEOUT_SECONDS,
               max_iter=MAX_ITER, save=SAVE):
    solve_handle, solver_name = solvers[solver_key]
    summaries = []
    paths = problem_paths()
    total_problems = len(paths)

    print(f"\n=== {solver_name} ===")
    for completed, path in enumerate(paths, start=1):
        problem_name = path.stem
        H, g, G, a, b = load_problem(path)
        print(problem_name)
        summary = run_problem(
            solve_handle, problem_name, H, g, G, a, b,
            runs=runs,
            timeout_seconds=timeout_seconds,
            max_iter=max_iter,
        )
        summaries.append(summary)

        if summary["solved"]:
            print(
                f"  summary: min = {summary['time_min']:.3e} s, "
                f"median = {summary['time_median']:.3e} s, "
                f"max = {summary['time_max']:.3e} s"
            )
        else:
            print(
                f"  failure: status = {summary['status']}, "
                f"pr = {summary['pr']:.3e}, dr = {summary['dr']:.3e}"
            )
        progress_width = 30
        filled = progress_width * completed // total_problems
        progress_bar = "#" * filled + "-" * (progress_width - filled)
        print(
            f"------------------------------------- "
            f"[{progress_bar}] {completed}/{total_problems} "
            f"({completed / total_problems:.0%})\n",
            flush=True,
        )

    solved_count = sum(1 for summary in summaries if summary["solved"])
    total_count = len(summaries)
    median_runtimes = [summary["time_median"] for summary in summaries if summary["solved"]]

    print(f"\nSolved {solved_count} / {total_count} problems.")
    if median_runtimes:
        print(f"Maximum median runtime: {np.max(median_runtimes):.3e} s.")
        print(f"Median of median runtimes: {np.median(median_runtimes):.3e} s.")
        print(f"Average median runtime: {np.mean(median_runtimes):.3e} s.")
    else:
        print("No solved runtimes recorded.")

    if save:
        save_solver_results(solver_name, summaries)

    return summaries


def parse_args():
    parser = argparse.ArgumentParser(description="Run the dense Maros-Meszaros QP benchmark.")
    parser.add_argument(
        "--solvers",
        nargs="+",
        choices=sorted(solvers),
        default=["daqp"],
        help="Solver keys to run.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=RUNS_PER_PROBLEM,
        help="Number of measured runs per problem.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=TIMEOUT_SECONDS,
        help="Runtime cutoff in seconds for each measured run.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=MAX_ITER,
        help="Maximum iterations passed to each solver.",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write result files.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.runs < 1:
        raise ValueError("--runs must be positive.")

    for solver_key in args.solvers:
        run_solver(
            solver_key,
            runs=args.runs,
            timeout_seconds=args.timeout,
            max_iter=args.max_iter,
            save=not args.no_save,
        )
