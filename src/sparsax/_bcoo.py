"""The solvers for JAX ``BCOO`` matrices."""

import jax.numpy as jnp

from ._cholmod import MODE_A, logdet, solve, update_solve
from ._klu import lu_logdet, lu_solve
from ._umfpack import umf_logdet, umf_solve


def _bcoo_parts(A):
    """Extract ``(Ai, Aj, Ax)`` from a JAX ``BCOO``-like sparse matrix.

    Duck-typed on ``.indices`` / ``.data`` so there is no hard dependency on
    ``jax.experimental.sparse``. Only a plain 2D matrix (no batch or dense
    dimensions) is supported.
    """
    idx = getattr(A, "indices", None)
    data = getattr(A, "data", None)
    if idx is None or data is None:
        raise TypeError("sparsax: expected a BCOO-like matrix with .indices and .data")
    if getattr(A, "n_batch", 0) or getattr(A, "n_dense", 0):
        raise ValueError(
            "sparsax: only a plain 2D BCOO (n_batch=0, n_dense=0) is supported"
        )
    if idx.ndim != 2 or idx.shape[-1] != 2:
        raise ValueError(
            f"sparsax: expected BCOO indices of shape (nnz, 2), got {idx.shape}"
        )
    # BCOO pads with entries at the out-of-bounds index (n, n), under fromdense's
    # nse or sum_duplicates, say.  They stand for nothing, so make them a zero at
    # (0, 0), which a duplicate merges away.
    shape = getattr(A, "shape", None)
    if shape is None:
        return idx[:, 0], idx[:, 1], data
    keep = jnp.all(idx < jnp.asarray(shape, idx.dtype), axis=1)
    return (
        jnp.where(keep, idx[:, 0], 0),
        jnp.where(keep, idx[:, 1], 0),
        jnp.where(keep, data, 0.0),
    )


def solve_bcoo(A, b, mode=MODE_A):
    """:func:`solve` for a JAX ``BCOO`` matrix ``A``.

    Equivalent to ``solve(A.indices[:, 0], A.indices[:, 1], A.data, b, ...)``.
    A full-symmetric BCOO works directly — only the upper triangle is read —
    and duplicate/unsorted entries are handled. The pattern cache keys on the
    index values, so the analysis-reuse speedup applies whenever ``A``'s
    sparsity pattern is stable across calls.
    """
    Ai, Aj, Ax = _bcoo_parts(A)
    return solve(Ai, Aj, Ax, b, mode=mode)


def logdet_bcoo(A):
    """:func:`logdet` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return logdet(Ai, Aj, Ax, A.shape[0])


def update_solve_bcoo(A, C, b, downdate=False, mode=MODE_A, return_logdet=False):
    """:func:`update_solve` for a JAX ``BCOO`` base matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return update_solve(
        Ai,
        Aj,
        Ax,
        C,
        b,
        downdate=downdate,
        mode=mode,
        return_logdet=return_logdet,
    )


def lu_solve_bcoo(A, b):
    """:func:`lu_solve` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return lu_solve(Ai, Aj, Ax, b)


def lu_logdet_bcoo(A):
    """:func:`lu_logdet` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return lu_logdet(Ai, Aj, Ax, A.shape[0])


def umf_solve_bcoo(A, b):
    """:func:`umf_solve` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return umf_solve(Ai, Aj, Ax, b)


def umf_logdet_bcoo(A):
    """:func:`umf_logdet` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return umf_logdet(Ai, Aj, Ax, A.shape[0])
