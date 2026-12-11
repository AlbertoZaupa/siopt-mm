from pathlib import Path
import sys

import pybind11
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parent
PACKAGE = "avisolver"
LIB_DIR = ROOT / PACKAGE / "lib"

# Python submodule -> native libraries to link.
SOLVERS = {
    "admm": ["admm", "linalg"],
}

if sys.platform == "darwin":
    runtime_library_dirs = ["@loader_path/lib"]
elif sys.platform.startswith("linux"):
    runtime_library_dirs = ["$ORIGIN/lib"]
else:
    raise SystemExit("Only macOS and Linux are supported")

required_libraries = sorted({
    library
    for libraries in SOLVERS.values()
    for library in libraries
})

# Preserves your current .so convention on both supported platforms.
for library in required_libraries:
    path = LIB_DIR / f"lib{library}.so"
    if not path.exists():
        raise SystemExit(f"missing {path}; build the native libraries first")

ext_modules = [
    Extension(
        name=f"{PACKAGE}.{solver}",
        sources=[f"{PACKAGE}/{solver}.cpp"],
        depends=[f"{PACKAGE}/positive_definiteness.hpp"],
        include_dirs=[
            pybind11.get_include(),
            str(ROOT),
            str(ROOT / "include"),
            str(ROOT / "linalg" / "include"),
        ],
        libraries=libraries,
        library_dirs=[str(LIB_DIR)],
        runtime_library_dirs=runtime_library_dirs,
        extra_compile_args=["-O3", "-std=c++17"],
        language="c++",
    )
    for solver, libraries in SOLVERS.items()
]

setup(
    name="avisolver",  # Distribution name; may differ from import name.
    version="0.1",
    description="Python bindings for the ADMM AVI solver",
    packages=[PACKAGE],
    package_data={
        PACKAGE: [
            f"lib/lib{library}.so"
            for library in required_libraries
        ],
    },
    ext_modules=ext_modules,
)
