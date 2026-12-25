"""sparsax: JAX-native sparse direct solvers via SuiteSparse.

Exposes SuiteSparse's sparse direct factorizations — CHOLMOD (Cholesky, for SPD
matrices), KLU and UMFPACK (LU, for general non-symmetric matrices) — as XLA FFI
custom calls, so solves run at full native speed inside ``@jax.jit`` (and
``lax.scan`` / ``lax.fori_loop``) with no Python callback overhead.

The two LU backends are interchangeable (``lu_*`` for KLU, ``umf_*`` for
UMFPACK) and differ only in which graph they are fast on: KLU reuses its pivot
ordering across value changes and wins several-fold while the graph is sparse;
UMFPACK re-pivots but is frontal and uses BLAS3, and wins several-fold once the
graph densifies. The crossover moves with ``n``, so :func:`lu_backend` picks between
them from the sparsity pattern.

The matrix is a symmetric positive definite matrix in COO format. Entries on
or above the diagonal (``Ai <= Aj``) are used; entries below the diagonal are
ignored, so you may pass either the full symmetric matrix or just its upper
triangle. Duplicate entries are summed.

Symbolic analysis (fill-reducing ordering + elimination tree) is cached inside
the extension, keyed on the sparsity pattern. Repeated solves with the same
pattern — the typical Gibbs-sampler loop — only pay for the numeric
refactorization, and solves with unchanged values skip even that.

For the "hold a numeric factor open" case — e.g. a shift-invert Krylov basis
that reuses one factorization across an unbounded sequence of solves whose RHS
depends on the previous solve's output — use :func:`factor` /
:func:`solve_factor` / :func:`logdet_factor`. These token-based primitives
guarantee reuse inside ``lax.fori_loop`` without relying on a host-side cache
surviving JIT-compiled iterations, and express recurrences that
:func:`factor_solve` (which fuses a *fixed* set of solves into one call) cannot.

Example::

    import jax, jax.numpy as jnp
    import sparsax

    jax.config.update("jax_enable_x64", True)

    @jax.jit
    def step(Ai, Aj, Ax, b):
        return sparsax.solve(Ai, Aj, Ax, b)   # full CHOLMOD speed in JIT

``solve`` is differentiable in ``Ax`` and ``b``, and ``logdet`` is
differentiable in ``Ax`` (reverse mode) via the selected inverse (:func:`selinv`)
— together the two pieces of a Gaussian log-density's gradient. Under
``jax.vmap`` the whole batch is solved in a single native FFI call that loops
in C++ and reuses the cached analysis. :func:`update_solve` exposes CHOLMOD's
rank-k update/downdate for cheap solves of ``(A ± C C') x = b`` with ``A`` held
fixed. The UMFPACK path mirrors the KLU one function for function
(:func:`umf_solve`, :func:`umf_logdet`, :func:`umf_factor` /
:func:`umf_solve_factor` / :func:`umf_logdet_factor`).
"""

import sparsax_cpp as _cpp  # noqa: F401  (the tests and benchmarks read its counters)

from ._bcoo import (
    logdet_bcoo,
    lu_logdet_bcoo,
    lu_solve_bcoo,
    solve_bcoo,
    umf_logdet_bcoo,
    umf_solve_bcoo,
    update_solve_bcoo,
)
from ._cholmod import (
    MODE_A,
    MODE_D,
    MODE_DLT,
    MODE_L,
    MODE_LD,
    MODE_LDLT,
    MODE_LT,
    MODE_P,
    MODE_PT,
    factor,
    factor_solve,
    logdet,
    logdet_factor,
    rcond,
    sample_gaussian,
    selinv,
    solve,
    solve_factor,
    update_solve,
)
from ._ghk import argmax_logprob
from ._klu import (
    lu_factor,
    lu_logdet,
    lu_logdet_factor,
    lu_rcond,
    lu_slogdet,
    lu_solve,
    lu_solve_factor,
)
from ._lu_backend import LUBackend, lu_backend
from ._settings import (
    cache_size,
    clear_cache,
    factorization_count,
    set_lu_cache_size,
    set_num_cache_size,
    set_options,
    set_pattern_cache_size,
    set_token_cache_size,
    set_umf_cache_size,
)
from ._umfpack import (
    umf_factor,
    umf_logdet,
    umf_logdet_factor,
    umf_rcond,
    umf_slogdet,
    umf_solve,
    umf_solve_factor,
)

try:
    # Single source of truth: the version in pyproject.toml, via the
    # installed distribution's metadata.
    from importlib.metadata import version as _dist_version

    __version__ = _dist_version("sparsax")
except Exception:  # running from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = [
    "solve",
    "logdet",
    "selinv",
    "rcond",
    "lu_rcond",
    "umf_rcond",
    "lu_slogdet",
    "umf_slogdet",
    "lu_backend",
    "LUBackend",
    "factor_solve",
    "factor",
    "solve_factor",
    "logdet_factor",
    "sample_gaussian",
    "update_solve",
    "argmax_logprob",
    "lu_solve",
    "lu_solve_bcoo",
    "lu_logdet",
    "lu_logdet_bcoo",
    "lu_factor",
    "lu_solve_factor",
    "lu_logdet_factor",
    "umf_solve",
    "umf_solve_bcoo",
    "umf_logdet",
    "umf_logdet_bcoo",
    "umf_factor",
    "umf_solve_factor",
    "umf_logdet_factor",
    "set_lu_cache_size",
    "set_umf_cache_size",
    "set_num_cache_size",
    "set_token_cache_size",
    "set_pattern_cache_size",
    "solve_bcoo",
    "logdet_bcoo",
    "update_solve_bcoo",
    "clear_cache",
    "cache_size",
    "factorization_count",
    "set_options",
    "MODE_A",
    "MODE_LDLT",
    "MODE_LD",
    "MODE_DLT",
    "MODE_L",
    "MODE_LT",
    "MODE_D",
    "MODE_P",
    "MODE_PT",
]
