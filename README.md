This repository provides the code for the Maros--Mészáros benchmark in the paper
```bibtex
@article{zaupa2026accelerating,
  title   = {Accelerating Convergence of {ADMM} for Quadratic
             Programming through Per-Constraint Penalty Adaptation},
  author  = {Zaupa, Alberto and Johansson, Mikael},
  journal = {arXiv preprint arXiv:2612.18827},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.18827},
  url     = {https://arxiv.org/abs/2612.18827}
}
```
In particular here you can find the solver code (implemented in C), together with its dense linear algebra backend, supporting supporting Arm-NEON or x86-AVX2 CPU architectures. **At the moment the code can only be run on Linux/MacOS, and if you CPU implements one of such architectures.**

## Installation and running the bench
If you haven't cloned the repository yet, run:
```
git clone git@github.com:AlbertoZaupa/siopt_mm.git --recurse-submodules
```
Otherwise, make sure you clone the mpcblas source code by running:
```
git submodule update --init
```
Setup a Python interpreter with the dependencies listed in [requirements.txt](requirements.txt). This step should be performed before building the solver, which includes a Python adapter based on ``pybind11``.

Now you can build the solver by running from the top level directory
```
make
```
The above will build the BLAS, the native solver code, and the Python adapter. **Note: make will automatically detect your target OS and CPU architecture. Compilation will fail if you are on Windows or your CPU isn't >=Arm-v8 or AVX2.**

Now you are ready to run the solver from Python. Try:
```
python -m mm_dense.main --solver admm --timeout 0.1
```
In the above ``--solver admm`` denotes per-constraint adaptive ADMM solver, and --timeout 0.5 gives a 0.1 second timeout for each problem. You can also run ``--solver {osqp, qpalm, daqp}``.

## A few notes on the solver
The repository actually implements both the QP solver based on per-constraint adaptive ADMM described in the paper, and an AVI solver based on the same algorithm, which extends naturally to this more general case.

Furthermore, we provide an update rule not discussed in the paper, called "cr" (complementarity residual). This rule appears to be more effective in general compared to "rb" (the equivalent of $\Psi_1$ in the paper), although no significant difference is observed on MM.

