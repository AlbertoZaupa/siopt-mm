from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy import sparse


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = BASE_DIR / "plots"


def count_nonzeros(matrix):
    if sparse.issparse(matrix):
        return matrix.nnz
    return np.count_nonzero(matrix)


def problem_metrics(path):
    data = loadmat(path)
    H = data["P"]
    G = data["A"]

    n = G.shape[1]
    m = G.shape[0]
    h_nnz = count_nonzeros(H)
    g_nnz = count_nonzeros(G)
    total_nnz = h_nnz + g_nnz
    total_entries = H.shape[0] * H.shape[1] + G.shape[0] * G.shape[1]

    return {
        "name": path.stem,
        "dimension": n + m,
        "density": total_nnz / total_entries,
    }


def load_metrics():
    problem_files = sorted(DATA_DIR.glob("*.mat"))
    if not problem_files:
        raise FileNotFoundError(f"No .mat problem files found in {DATA_DIR}.")
    return [problem_metrics(path) for path in problem_files]


def plot_sparsity(metrics):
    dimensions = np.array([item["dimension"] for item in metrics], dtype=float)
    densities = np.array([item["density"] for item in metrics], dtype=float)

    order = np.argsort(dimensions)
    dimensions = dimensions[order]
    densities = densities[order]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(dimensions, densities, s=32, alpha=0.8, edgecolors="none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"dimensionality", fontsize=16)
    ax.set_ylabel(r"sparsity", fontsize=16)
    ax.set_title("Maros-Meszaros, sparsity vs dimensionality", fontsize=18)
    ax.grid(True, which="both", linestyle=":", linewidth=0.8)
    fig.tight_layout()

    PLOTS_DIR.mkdir(exist_ok=True)
    output_path = PLOTS_DIR / "sparsity.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    output_path = plot_sparsity(load_metrics())
    print(f"Saved {output_path}")
