"""Choosing between the two LU backends from the sparsity pattern."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import sparsax_cpp as _cpp

from ._klu import (
    lu_factor,
    lu_logdet,
    lu_logdet_factor,
    lu_rcond,
    lu_slogdet,
    lu_solve,
    lu_solve_factor,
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


class LUBackend(NamedTuple):
    """One LU backend's functions, all with the ``lu_*`` signatures."""

    name: str  #: ``"klu"`` or ``"umfpack"``
    solve: Callable
    factor: Callable
    solve_factor: Callable
    logdet: Callable
    logdet_factor: Callable
    slogdet: Callable
    rcond: Callable


# KLU's flops per factor entry above which UMFPACK is the faster backend, by what the
# factor is for.  A log-determinant moves the crossover down, because UMFPACK reads it
# from the library where KLU sums logarithms.
_LU_UMFPACK_ABOVE = {"solve": 66.0, "logdet": 47.0}


_LU_WORK_PER_ENTRY = {}


def lu_backend(Ai, Aj, n, backend="auto", workload="solve"):
    """Choose the faster LU backend for a sparsity pattern.

    KLU's left-looking factorization wins on sparse graphs, such as contiguity and
    few-neighbour k-NN weights.  UMFPACK's multifrontal one, which hands dense
    fronts to BLAS, wins once those fronts grow.  One number decides between them:
    KLU's flops per factor entry, roughly the size of a typical front.  Mean degree
    does not decide it, because the crossover degree falls as ``n`` grows.

    The choice depends on the pattern alone, never on the values or on a timing, so
    a fixed seed reproduces the same draws: a sampler turns a 1e-15 difference in
    rounding into a different chain within a few dozen sweeps.  Measuring the pattern
    costs one KLU factorization, once per pattern per process.  The thresholds come
    from an Apple M3 Max; on other hardware they may shift, which moves near-ties.

    Args:
        Ai, Aj: COO pattern, concrete rather than traced.  Duplicates and the order
            of entries do not matter.
        n: matrix dimension.
        backend: ``"auto"`` (default), or ``"klu"`` or ``"umfpack"`` to pin one.
        workload: what the factors are mostly for: ``"solve"`` (default) or
            ``"logdet"``.

    Returns:
        :class:`LUBackend`, whose ``solve``, ``factor``, ``solve_factor``, ``logdet``,
        ``logdet_factor``, ``slogdet`` and ``rcond`` have the ``lu_*`` signatures.
        Tokens belong to the backend that issued them.
    """
    if backend not in ("auto", "klu", "umfpack"):
        raise ValueError(f'backend must be "auto", "klu" or "umfpack", got {backend!r}')
    if workload not in _LU_UMFPACK_ABOVE:
        raise ValueError(f"workload must be one of {sorted(_LU_UMFPACK_ABOVE)}")
    if backend == "auto":
        Ai = np.ascontiguousarray(Ai, dtype=np.int32)
        Aj = np.ascontiguousarray(Aj, dtype=np.int32)
        n = int(n)
        key = hash((n, Ai.tobytes(), Aj.tobytes()))
        per_entry = _LU_WORK_PER_ENTRY.get(key)
        if per_entry is None:
            work = _cpp.lu_work(Ai, Aj, n)
            per_entry = work["flops"] / max(work["lnz"] + work["unz"], 1.0)
            _LU_WORK_PER_ENTRY[key] = per_entry
        backend = "umfpack" if per_entry > _LU_UMFPACK_ABOVE[workload] else "klu"
    if backend == "umfpack":
        return LUBackend(
            "umfpack",
            umf_solve,
            umf_factor,
            umf_solve_factor,
            umf_logdet,
            umf_logdet_factor,
            umf_slogdet,
            umf_rcond,
        )
    return LUBackend(
        "klu",
        lu_solve,
        lu_factor,
        lu_solve_factor,
        lu_logdet,
        lu_logdet_factor,
        lu_slogdet,
        lu_rcond,
    )
