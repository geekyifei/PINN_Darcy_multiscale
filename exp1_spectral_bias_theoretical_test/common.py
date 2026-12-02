"""Constants shared by the spectral-bias computation scripts.

Deliberately stdlib-only: ``cap_thread_pools`` has to run *before* numpy is
imported anywhere in the process.

* ``EIG_FLOOR`` is the relative eigenvalue below which the NTK spectrum is
  numerical noise.  The kernel, dynamics, and training scripts partition the
  spectrum on it and must agree, or a "null space" in one script becomes a
  resolved mode in another.
* ``cap_thread_pools`` caps the BLAS/OpenMP pools; see its docstring.
"""

from __future__ import annotations

import os

# Relative floor on the NTK spectrum: lambda_i <= EIG_FLOOR * lambda_1 is
# indistinguishable from zero in float64, hence unlearnable at any finite time.
EIG_FLOOR = 1.0e-14

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def cap_thread_pools(n_threads: int | None = None) -> None:
    """Cap every BLAS/OpenMP pool.  **Call before importing numpy.**

    torch and scipy each load their own OpenMP runtime.  With neither pool
    capped they oversubscribe the machine and LAPACK collapses: a 1024x1024
    ``eigh`` measured 0.13 s with a cap and over 100 s without one, a factor of
    ~800.  At 16384x16384 that is the difference between minutes and never
    finishing, and the failure mode is silent -- the run simply appears to hang
    in the eigendecomposition.

    ``n_threads=None`` picks a value that leaves a couple of cores free.
    ``setdefault`` means an explicit choice from the environment still wins.
    """
    if n_threads is None:
        n_threads = max(1, min(8, (os.cpu_count() or 4) - 2))
    for var in _THREAD_VARS:
        os.environ.setdefault(var, str(n_threads))
