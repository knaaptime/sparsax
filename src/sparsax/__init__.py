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

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import sparsax_cpp as _cpp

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

for _name, _handler in _cpp.ffi_handlers().items():
    jax.ffi.register_ffi_target(_name, _handler, platform="cpu")

# Solve modes, matching cholmod.h's system codes. MODE_A solves A x = b.
# The factorization is P'LL'P = A, so e.g. sampling from N(0, A^{-1}) is
# solve(..., z, mode=MODE_LT) followed by solve(..., ., mode=MODE_PT).
MODE_A = 0
MODE_LDLT = 1
MODE_LD = 2
MODE_DLT = 3
MODE_L = 4
MODE_LT = 5
MODE_D = 6
MODE_P = 7
MODE_PT = 8


def _require_x64():
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "sparsax requires 64-bit mode. Call "
            'jax.config.update("jax_enable_x64", True) before using it.'
        )


def _solve_batched(Ai, Aj, Ax, b, mode):
    # One FFI call for a whole batch (leading axis 0): Ax is (B, nnz), b is
    # (B, n[, nrhs]); the C++ handler loops over B reusing the cached analysis.
    call = jax.ffi.ffi_call(
        "sparsax_solve_batched_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
    )
    return call(Ai, Aj, Ax, b, mode=np.int64(mode))


def _solve_as_columns(solve, b, n_axis=1):
    """A batch of right-hand sides against one factor, as extra columns of one solve.

    ``b`` has the batch on axis 0 and ``n`` on ``n_axis``: ``(B, ..., n[, k])``
    goes to ``solve`` as ``(..., n, B * k)``.  Every element shares a factor, so a
    single call hashes ``Ax`` once and reaches the threaded multi-column kernels,
    where a batched call hashes it per element and solves one column at a time.
    """
    if b.size == 0:
        return jnp.zeros_like(b)
    columns = b.shape[0] * int(np.prod(b.shape[n_axis + 1 :], dtype=np.int64))
    block = jnp.moveaxis(b, 0, -1).reshape(b.shape[1 : n_axis + 1] + (columns,))
    x = solve(block)
    return jnp.moveaxis(x.reshape(b.shape[1:] + (b.shape[0],)), -1, 0)


# jax.jit for a native call.  A call made outside jit would otherwise trace and
# dispatch each of its operations again every time -- about 2 ms for a solve, whatever
# its size, against 10 us compiled.  inline leaves an enclosing jit's program as it was.
#
# Convert arguments with jnp.asarray before they get here, though it costs more than
# the call.  Compiled code may read a numpy argument in place, and it runs after the
# call returns, so a caller that reuses its array would change a solve under way.
_compiled = functools.partial(jax.jit, inline=True)


def _first_row(rows):
    """Row 0 of a batched index array, or an error if another row differs."""
    call = jax.ffi.ffi_call(
        "sparsax_shared_pattern_s32",
        jax.ShapeDtypeStruct(rows.shape[1:], rows.dtype),
        vmap_method="broadcast_all",
    )
    return call(rows)


def _share_pattern(Ai, Aj, Ai_batched, Aj_batched):
    """Collapse a batch of copies of one COO pattern back to the pattern.

    A ``vmap`` batch shares one sparsity pattern: the factorization cache and the
    batched handlers are built around a single symbolic analysis, and only ``Ax`` and
    the right-hand sides may vary.  Callers normally pass ``Ai`` and ``Aj`` unbatched.

    Copies still arrive batched, because batching a ``lax.cond`` or ``lax.scan``
    lifts everything its body closes over into the batch.  So an ordinary

        jax.vmap(lambda ...: lax.cond(p, lambda _: solve(Ai, Aj, Ax, b), ...))

    hands these rules a ``[B, n_nz]`` pattern whose rows are all equal.  Whether they
    are is known only at run time, so a native call compares them, and raises if a
    batch really does mix patterns.
    """
    if Ai_batched:
        Ai = _first_row(Ai)
    if Aj_batched:
        Aj = _first_row(Aj)
    return Ai, Aj


# Batched FFI calls wrapped so that a further vmap folds into the existing
# batch axis.  Without this, a second level of vmap -- jax.hessian,
# jacfwd(jacrev(...)), or a user's vmap of a vmap -- reaches the raw batched
# ffi_call, which has no batching rule.
_NESTABLE = {}


def _nestable(batched, flag):
    """``batched(Ai, Aj, Ax, b, flag)`` as a call that supports nested ``vmap``.

    ``Ax`` and ``b`` carry a leading batch axis.  Under another ``vmap`` the
    outer and existing axes are merged, the same batched handler solves the
    whole block, and the result is split again -- recursively, so any depth of
    nesting reduces to one native call.
    """
    key = (batched, flag)
    if key in _NESTABLE:
        return _NESTABLE[key]

    @jax.custom_batching.custom_vmap
    def call(Ai, Aj, Ax, b):
        return batched(Ai, Aj, Ax, b, flag)

    @call.def_vmap
    def _call_vmap(axis_size, in_batched, Ai, Aj, Ax, b):
        Ai_batched, Aj_batched, Ax_batched, b_batched = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_batched, Aj_batched)
        if not Ax_batched and not b_batched:
            return call(Ai, Aj, Ax, b), False
        if not Ax_batched:
            # Each inner element's factor serves the whole outer batch of b.
            x = _solve_as_columns(lambda r: call(Ai, Aj, Ax, r), b, n_axis=2)
            return x, True
        if not b_batched:
            b = jnp.broadcast_to(b, (axis_size,) + b.shape)
        outer, inner = Ax.shape[0], Ax.shape[1]
        x = call(
            Ai,
            Aj,
            Ax.reshape((outer * inner,) + Ax.shape[2:]),
            b.reshape((outer * inner,) + b.shape[2:]),
        )
        return x.reshape((outer, inner) + x.shape[1:]), True

    _NESTABLE[key] = call
    return call


def _matrix_call(target, batched_target, n, element_shape, dtype):
    """``f(Ai, Aj, Ax)`` for a native call that takes a matrix and no right-hand side.

    ``element_shape(Ai)`` is the shape of one result.  Under ``vmap`` over ``Ax`` the
    whole batch is one call to ``batched_target``, which runs its elements on several
    threads, and an outer ``vmap`` merges into the same call.
    """
    key = (target, n)
    if key in _NESTABLE:
        return _NESTABLE[key]

    @jax.custom_batching.custom_vmap
    def batched(Ai, Aj, Ax):
        shape = (Ax.shape[0],) + element_shape(Ai)
        call = jax.ffi.ffi_call(batched_target, jax.ShapeDtypeStruct(shape, dtype))
        return call(Ai, Aj, Ax, n=np.int64(n))

    @batched.def_vmap
    def _batched_vmap(axis_size, in_batched, Ai, Aj, Ax):
        Ai_batched, Aj_batched, Ax_batched = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_batched, Aj_batched)
        if not Ax_batched:
            return batched(Ai, Aj, Ax), False
        outer, inner = Ax.shape[0], Ax.shape[1]
        out = batched(Ai, Aj, Ax.reshape((outer * inner,) + Ax.shape[2:]))
        return out.reshape((outer, inner) + out.shape[1:]), True

    @jax.custom_batching.custom_vmap
    def single(Ai, Aj, Ax):
        call = jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(element_shape(Ai), dtype))
        return call(Ai, Aj, Ax, n=np.int64(n))

    @single.def_vmap
    def _single_vmap(axis_size, in_batched, Ai, Aj, Ax):
        Ai_batched, Aj_batched, Ax_batched = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_batched, Aj_batched)
        if not Ax_batched:
            return single(Ai, Aj, Ax), False
        return batched(Ai, Aj, Ax), True

    call = _NESTABLE[key] = _compiled(single)
    return call


def _token_logdet_call(target, batched_target):
    """``f(token) -> logdet``, whose ``vmap`` over tokens is one batched call."""
    if target in _NESTABLE:
        return _NESTABLE[target]

    @jax.custom_batching.custom_vmap
    def batched(token):
        call = jax.ffi.ffi_call(
            batched_target, jax.ShapeDtypeStruct(token.shape[:1], jnp.float64)
        )
        return call(token)

    @batched.def_vmap
    def _batched_vmap(axis_size, in_batched, token):
        outer, inner = token.shape[0], token.shape[1]
        out = batched(token.reshape((outer * inner, 2)))
        return out.reshape((outer, inner)), True

    @jax.custom_batching.custom_vmap
    def single(token):
        call = jax.ffi.ffi_call(target, jax.ShapeDtypeStruct((), jnp.float64))
        return call(token)

    @single.def_vmap
    def _single_vmap(axis_size, in_batched, token):
        return batched(token), True

    call = _NESTABLE[target] = _compiled(single)
    return call


def _token_solve_batched(target, attr):
    """The batched token handler ``target`` as ``f(token, b, flag)``."""

    def f(token, b, flag):
        call = jax.ffi.ffi_call(target, jax.ShapeDtypeStruct(b.shape, b.dtype))
        return call(token, b, **{attr: np.int64(flag)})

    return f


def _nestable_token_solve(target, attr, flag):
    """A batched token solve (``(B, 2)``, ``(B, n[, k])``) that supports nested ``vmap``.

    The token counterpart of :func:`_nestable`: an outer batch of tokens merges
    into the existing batch axis, and an outer batch of ``b`` alone becomes extra
    columns for each token's factor.
    """
    key = (target, attr, flag)
    if key in _NESTABLE:
        return _NESTABLE[key]

    batched = _token_solve_batched(target, attr)

    @jax.custom_batching.custom_vmap
    def call(token, b):
        return batched(token, b, flag)

    @call.def_vmap
    def _call_vmap(axis_size, in_batched, token, b):
        token_batched, b_batched = in_batched
        if not token_batched:
            return _solve_as_columns(lambda r: call(token, r), b, n_axis=2), True
        if not b_batched:
            b = jnp.broadcast_to(b, (axis_size,) + b.shape)
        outer, inner = token.shape[0], token.shape[1]
        x = call(
            token.reshape((outer * inner, 2)),
            b.reshape((outer * inner,) + b.shape[2:]),
        )
        return x.reshape((outer, inner) + x.shape[1:]), True

    _NESTABLE[key] = call
    return call


def _token_solve_vmap(dispatch, target, attr, flag, axis_size, in_batched, token, b):
    """The ``vmap`` rule shared by the three backends' token solves."""
    token_batched, b_batched = in_batched
    if not token_batched:
        return _solve_as_columns(lambda r: dispatch(token, r), b), True
    if not b_batched:
        b = jnp.broadcast_to(b, (axis_size,) + b.shape)
    return _nestable_token_solve(target, attr, flag)(token, b), True


# One custom_vmap-wrapped dispatcher per solve mode: an ordinary (unbatched)
# FFI call normally.  Under vmap over the values it routes to the batched handler,
# so the batch loop runs in C++ instead of as XLA per-iteration dispatch; under
# vmap over b alone it stays one call, with the batch as extra columns
# (_solve_as_columns). Ai/Aj are shared across the batch (see _share_pattern), so
# they are not broadcast.
_DISPATCH = {}


def _make_solve_dispatch(mode):
    @jax.custom_batching.custom_vmap
    def dispatch(Ai, Aj, Ax, b):
        call = jax.ffi.ffi_call(
            "sparsax_solve_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
        )
        return call(Ai, Aj, Ax, b, mode=np.int64(mode))

    @dispatch.def_vmap
    def _dispatch_vmap(axis_size, in_batched, Ai, Aj, Ax, b):
        Ai_batched, Aj_batched, Ax_batched, b_batched = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_batched, Aj_batched)
        if not Ax_batched and not b_batched:
            return dispatch(Ai, Aj, Ax, b), False
        if not Ax_batched:
            return _solve_as_columns(lambda r: dispatch(Ai, Aj, Ax, r), b), True
        if not b_batched:
            b = jnp.broadcast_to(b, (axis_size,) + b.shape)
        return _nestable(_solve_batched, mode)(Ai, Aj, Ax, b), True

    return dispatch


def _solve_ffi(Ai, Aj, Ax, b, mode):
    dispatch = _DISPATCH.get(mode)
    if dispatch is None:
        dispatch = _DISPATCH[mode] = _compiled(_make_solve_dispatch(mode))
    return dispatch(Ai, Aj, Ax, b)


def _coo_matvec(Ai, Aj, Ax, v, upper):
    """``A @ v`` for a COO matrix, with duplicates summed.

    With ``upper=True`` the matrix is symmetric and held by its upper
    triangle, :func:`solve`'s convention: an entry with ``Ai < Aj`` stands for
    both ``(i, j)`` and ``(j, i)``, and entries with ``Ai > Aj`` are ignored.
    """
    n = v.shape[0]

    def spread(w, src, dst):
        wv = w[:, None] * v[src] if v.ndim == 2 else w * v[src]
        return jax.ops.segment_sum(wv, dst, num_segments=n)

    if not upper:
        return spread(Ax, Aj, Ai)
    off = jnp.where(Ai < Aj, Ax, 0.0)
    diag = jnp.where(Ai == Aj, Ax, 0.0)
    return spread(off, Aj, Ai) + spread(off, Ai, Aj) + spread(diag, Ai, Ai)


def _implicit_solve(Ai, Aj, Ax, b, solve, transpose_solve=None, upper=False):
    """``x = A^{-1} b`` with autodiff of any order, via ``jax.lax.custom_linear_solve``.

    The native solvers have no derivative rules of their own and need none:
    differentiating ``A x = b`` gives ``A dx = db - dA x``, so every derivative
    of a solve is another solve.  ``custom_linear_solve`` applies that
    identity, taking derivatives with respect to ``Ax`` through the COO
    ``matvec`` and transposing with ``transpose_solve`` (the same factor, so
    no refactorisation), recursively -- forward and reverse mode, to any
    order.  A hand-written ``custom_vjp`` whose backward pass calls the raw
    kernel supports only a first derivative.

    Args:
        solve: ``(Ax, r) -> A^{-1} r`` via a native kernel.
        transpose_solve: ``(Ax, r) -> A^{-T} r``; omit when ``A`` is symmetric.
        upper: ``A`` is symmetric and stored by its upper triangle.
    """
    # The kernels are never differentiated; derivatives with respect to Ax
    # come from matvec.
    Ax_const = jax.lax.stop_gradient(Ax)
    symmetric = transpose_solve is None
    return jax.lax.custom_linear_solve(
        lambda v: _coo_matvec(Ai, Aj, Ax, v, upper),
        b,
        solve=lambda _matvec, r: solve(Ax_const, r),
        transpose_solve=None
        if symmetric
        else (lambda _matvec, r: transpose_solve(Ax_const, r)),
        symmetric=symmetric,
    )


@_compiled
def _solve_spd(Ai, Aj, Ax, b):
    # AD by implicit differentiation (see _implicit_solve).  For the
    # gradient this reproduces the classic rule -- v = A^{-1} g gives db = v
    # and, for a stored upper-triangle entry (i, j), dAx = -(v_i x_j + v_j x_i)
    # (i < j) or -v_i x_i (i == j), with ignored lower-triangle entries zero --
    # and it extends to derivatives of any order.
    return _implicit_solve(
        Ai,
        Aj,
        Ax,
        b,
        solve=lambda Ax_, r: _solve_ffi(Ai, Aj, Ax_, r, MODE_A),
        upper=True,
    )


def solve(Ai, Aj, Ax, b, mode=MODE_A):
    """Solve ``A x = b`` for symmetric positive definite sparse ``A``.

    Works inside ``@jax.jit``; the sparsity pattern's symbolic analysis is
    computed once and cached across calls.

    Args:
        Ai: ``[n_nz]`` int32 — COO row indices.
        Aj: ``[n_nz]`` int32 — COO column indices. Entries with ``Ai > Aj``
            are ignored (the matrix is taken from the upper triangle).
        Ax: ``[n_nz]`` float64 — COO values. Duplicates are summed.
        b: ``[n]`` or ``[n, n_rhs]`` float64 — right-hand side(s).
        mode: which system to solve, one of the ``MODE_*`` constants.
            ``MODE_A`` (default) solves ``A x = b``; other modes expose the
            factor parts (e.g. ``MODE_LT`` for ``L^T x = b``).

    Returns:
        ``x`` with the same shape as ``b``.

    Raises:
        Exception: if the matrix is not positive definite (raised by the XLA
            runtime with the CHOLMOD failure column in the message).
            ``set_options(on_failure="nan")`` returns NaN instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    b = jnp.asarray(b, jnp.float64)
    if b.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b.shape}")
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )

    if mode != MODE_A:
        # Factor-part solves are building blocks (e.g. MVN sampling); AD
        # through them is not defined.
        return _solve_ffi(Ai, Aj, Ax, b, mode)

    return _solve_spd(Ai, Aj, Ax, b)


# --- KLU: sparse LU for non-symmetric A (e.g. A = I - rho W) ---------------
#
# The spatial-econometrics counterpart to :func:`solve`: when W is
# row-standardised (or otherwise asymmetric and not d-symmetrisable), A is
# non-symmetric and CHOLMOD does not apply, so these route to SuiteSparse KLU
# instead. Same JIT/vmap story — the pattern's symbolic analysis is cached and
# a whole vmap batch is solved in one native call — but backed by an LU factor
# cache (see set_lu_cache_size) so a factor-once-solve-many sweep (a shift-invert
# Krylov basis at a fixed rho, say) reuses the factor across chains under vmap.


def _lu_solve_batched(Ai, Aj, Ax, b, trans):
    # One FFI call for a whole batch (leading axis 0): the C++ handler loops over
    # B, reusing the cached analysis and the LU factor cache.
    call = jax.ffi.ffi_call(
        "sparsax_lu_solve_batched_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
    )
    return call(Ai, Aj, Ax, b, trans=np.int64(trans))


_LU_DISPATCH = {}


def _make_lu_dispatch(trans):
    @jax.custom_batching.custom_vmap
    def dispatch(Ai, Aj, Ax, b):
        call = jax.ffi.ffi_call(
            "sparsax_lu_solve_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
        )
        return call(Ai, Aj, Ax, b, trans=np.int64(trans))

    @dispatch.def_vmap
    def _dispatch_vmap(axis_size, in_batched, Ai, Aj, Ax, b):
        Ai_batched, Aj_batched, Ax_batched, b_batched = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_batched, Aj_batched)
        if not Ax_batched and not b_batched:
            return dispatch(Ai, Aj, Ax, b), False
        if not Ax_batched:
            return _solve_as_columns(lambda r: dispatch(Ai, Aj, Ax, r), b), True
        if not b_batched:
            b = jnp.broadcast_to(b, (axis_size,) + b.shape)
        return _nestable(_lu_solve_batched, trans)(Ai, Aj, Ax, b), True

    return dispatch


def _lu_solve_ffi(Ai, Aj, Ax, b, trans):
    dispatch = _LU_DISPATCH.get(trans)
    if dispatch is None:
        dispatch = _LU_DISPATCH[trans] = _compiled(_make_lu_dispatch(trans))
    return dispatch(Ai, Aj, Ax, b)


@_compiled
def _lu_solve_general(Ai, Aj, Ax, b):
    # AD by implicit differentiation (see _implicit_solve); the adjoint
    # system A^T v = g reuses the same cached factor (trans=1).  The gradient
    # is db = v, dAx[k] = -v_i x_j for COO entry k at (i, j).
    return _implicit_solve(
        Ai,
        Aj,
        Ax,
        b,
        solve=lambda Ax_, r: _lu_solve_ffi(Ai, Aj, Ax_, r, 0),
        transpose_solve=lambda Ax_, r: _lu_solve_ffi(Ai, Aj, Ax_, r, 1),
    )


def lu_solve(Ai, Aj, Ax, b):
    """Solve ``A x = b`` for a general (non-symmetric) sparse ``A`` via KLU.

    The LU analogue of :func:`solve`: use it when ``A`` is not symmetric
    positive definite — e.g. ``A = I - rho W`` for a row-standardised spatial
    weights matrix ``W``. Works inside ``@jax.jit`` / ``lax.scan``; the sparsity
    pattern's fill-reducing analysis is computed once and cached, and under
    ``jax.vmap`` the whole batch is solved in a single native FFI call.

    Args:
        Ai: ``[n_nz]`` int32 — COO row indices.
        Aj: ``[n_nz]`` int32 — COO column indices. Unlike :func:`solve`, the
            full matrix is used (no upper-triangle folding).
        Ax: ``[n_nz]`` float64 — COO values. Duplicates are summed.
        b: ``[n]`` or ``[n, n_rhs]`` float64 — right-hand side(s).

    Returns:
        ``x`` with the same shape as ``b``.

    Raises:
        Exception: if ``A`` is singular or holds a non-finite value (raised by
            the XLA runtime with the KLU failure status in the message).
            ``set_options(on_failure="nan")`` returns NaN instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    b = jnp.asarray(b, jnp.float64)
    if b.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b.shape}")
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )

    return _lu_solve_general(Ai, Aj, Ax, b)


def lu_solve_bcoo(A, b):
    """:func:`lu_solve` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return lu_solve(Ai, Aj, Ax, b)


# --- KLU logdet + factor tokens (non-symmetric analogue) --------------------
#
# lu_logdet computes log|det(A)| from the KLU factor's U diagonal — an O(n) C
# side sum, far cheaper than anything Python-side, and genuinely needed for
# non-symmetric spatial models where log|I - rho W| appears in the log-likelihood
# Jacobian and W is row-standardised (cannot go through CHOLMOD).
#
# lu_factor / lu_solve_factor / lu_logdet_factor are the non-symmetric analogue
# of the CHOLMOD factor / solve_factor / logdet_factor token primitives: hold a
# KLU numeric factor open across an unbounded sequence of solves + a logdet
# without re-hashing Ax or refactoring. The token holds a strong shared_ptr to
# the numeric factor, so the per-pattern cache cannot evict it while the token is
# live. This expresses the recurrence V_{j+1} = A^{-1}(G V_j) that lu_solve
# cannot (the next solve's RHS depends on the previous solve's output).


def _lu_logdet_ffi(Ai, Aj, Ax, n):
    return _matrix_call(
        "sparsax_lu_logdet_f64",
        "sparsax_lu_logdet_batched_f64",
        n,
        lambda _: (),
        jnp.float64,
    )(Ai, Aj, Ax)


def lu_logdet(Ai, Aj, Ax, n):
    """Log-determinant of a general (non-symmetric) sparse matrix via KLU.

    The non-symmetric counterpart of :func:`logdet`: computes
    ``log|det(A)|`` from the KLU factor's ``U`` diagonal (plus the row-scale
    correction), an ``O(n)`` C-side sum. Use it when ``A`` is not symmetric
    positive definite — e.g. ``A = I - rho W`` for a row-standardised spatial
    weights matrix ``W``. Works inside ``@jax.jit`` / ``lax.scan``; shares the
    per-pattern factor cache with :func:`lu_solve`, so a ``lu_solve`` and a
    ``lu_logdet`` with identical values factorize only once.

    Not differentiable (the non-symmetric logdet gradient is the full selected
    inverse, which KLU does not expose). Use :func:`logdet` for symmetric ``A``
    when a gradient is needed.

    Args:
        Ai, Aj: ``[n_nz]`` int32 — COO row/column indices (full matrix, no
            upper-triangle folding, unlike :func:`logdet`).
        Ax: ``[n_nz]`` float64 — COO values. Duplicates are summed.
        n: matrix dimension (static Python int).

    Returns:
        Scalar float64 ``log(abs(det(A)))``.

    Raises:
        Exception: if ``A`` is singular or holds a non-finite value.
            ``set_options(on_failure="nan")`` returns NaN instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    return _lu_logdet_ffi(Ai, Aj, Ax, int(n))


def _lu_slogdet_ffi(Ai, Aj, Ax, n):
    return _matrix_call(
        "sparsax_lu_slogdet_f64",
        "sparsax_lu_slogdet_batched_f64",
        n,
        lambda _: (2,),
        jnp.float64,
    )(Ai, Aj, Ax)


def lu_slogdet(Ai, Aj, Ax, n):
    """Sign and log-absolute-determinant of a sparse matrix via KLU.

    :func:`lu_logdet` with the sign that its absolute value drops, as in
    :func:`numpy.linalg.slogdet`.  The sign shows when a spatial parameter has crossed a
    singularity: ``det(I - rho W)`` is positive at ``rho = 0`` and changes sign each
    time ``rho`` passes the reciprocal of a real eigenvalue of ``W``.  Shares the
    factor cache with :func:`lu_solve`.  Not differentiable.

    Args:
        Ai, Aj, Ax, n: as in :func:`lu_logdet`.

    Returns:
        ``(sign, logabsdet)``, each a float64 scalar; ``sign`` is 1.0 or -1.0.

    Raises:
        Exception: if ``A`` is singular or holds a non-finite value.
            ``set_options(on_failure="nan")`` returns NaN for both instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    out = _lu_slogdet_ffi(Ai, Aj, Ax, int(n))
    return out[..., 0], out[..., 1]


def lu_rcond(Ai, Aj, Ax, n):
    """A cheap estimate of the reciprocal condition number of ``A``, via KLU.

    The smallest over the largest pivot of ``U``: 1 is perfectly conditioned, and
    near 0 means nearly singular.  It reads the factor, so it costs nothing beyond
    the factorization, which it shares with :func:`lu_solve`, but it is a rough
    indicator rather than a bound.  KLU scales the rows first, so a matrix that is
    merely badly scaled is not flagged, and values from different backends are not
    comparable.  Not differentiable.

    Args:
        Ai, Aj, Ax, n: as in :func:`lu_logdet`.

    Returns:
        Scalar float64 in ``[0, 1]``.

    Raises:
        Exception: if ``A`` is exactly singular or holds a non-finite value.
            ``set_options(on_failure="nan")`` returns NaN instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    return _matrix_call(
        "sparsax_lu_rcond_f64",
        "sparsax_lu_rcond_batched_f64",
        int(n),
        lambda _: (),
        jnp.float64,
    )(Ai, Aj, Ax)


def lu_logdet_bcoo(A):
    """:func:`lu_logdet` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return lu_logdet(Ai, Aj, Ax, A.shape[0])


def _lu_factor_ffi(Ai, Aj, Ax, n):
    # vmap(lu_factor) gives each batch element its own factor and token.
    return _matrix_call(
        "sparsax_lu_factor_f64",
        "sparsax_lu_factor_batched_f64",
        n,
        lambda _: (2,),
        jnp.int64,
    )(Ai, Aj, Ax)


def lu_factor(Ai, Aj, Ax, n):
    """Factor general (non-symmetric) ``A`` once via KLU, return a token.

    The non-symmetric counterpart of :func:`factor`. The token is an opaque
    ``int64[2]`` array carrying a strong reference to a KLU numeric factor held
    in the extension's token table. Pass it to :func:`lu_solve_factor` and
    :func:`lu_logdet_factor` to issue an unbounded sequence of solves and a
    logdet against the same factor — no refactoring and no per-call re-hash of
    ``Ax``. The per-pattern cache cannot evict the factor while the token is live.

    This is the recurrence primitive that :func:`lu_solve` cannot express:
    ``V_{j+1} = A^{-1}(G V_j)`` (a shift-invert Krylov basis for a
    non-symmetric ``A``) needs the previous solve's output as the next solve's
    input, which a single fused call cannot represent.

    Not differentiable. Use :func:`lu_solve` when gradients are needed.

    Args:
        Ai, Aj: ``[n_nz]`` int32 — COO row/column indices (full matrix).
        Ax: ``[n_nz]`` float64 — COO values.
        n: matrix dimension (static Python int).

    Returns:
        ``Factor`` — an opaque ``int64[2]`` token. Not meant to be inspected;
        pass to :func:`lu_solve_factor` / :func:`lu_logdet_factor`.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    return _lu_factor_ffi(Ai, Aj, Ax, int(n))


# One custom_vmap-wrapped dispatcher per trans flag, mirroring solve_factor's
# dispatcher: vmap over b (one token, many RHS) reuses the token; the batch loop
# runs in C++.
_LU_SF_DISPATCH = {}


def _make_lu_solve_factor_dispatch(trans):
    @jax.custom_batching.custom_vmap
    def dispatch(token, b):
        call = jax.ffi.ffi_call(
            "sparsax_lu_solve_factor_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
        )
        return call(token, b, trans=np.int64(trans))

    @dispatch.def_vmap
    def _dispatch_vmap(axis_size, in_batched, token, b):
        return _token_solve_vmap(
            dispatch,
            "sparsax_lu_solve_factor_batched_f64",
            "trans",
            trans,
            axis_size,
            in_batched,
            token,
            b,
        )

    return dispatch


def lu_solve_factor(token, b, trans=False):
    """Solve ``A x = b`` (or ``A^T x = b``) using a pre-computed KLU factor.

    Reuses the numeric factor held in ``token`` (from :func:`lu_factor``); costs
    ``O(nnz(L+U) * n_rhs)`` triangular solves, no factorization. The factor is
    not consumed — call :func:`lu_solve_factor` as many times as needed against
    the same token. Not differentiable. Use :func:`lu_solve` when
    gradients are needed.

    Args:
        token: ``Factor`` from :func:`lu_factor` (an opaque ``int64[2]`` array).
        b: ``[n]`` or ``[n, n_rhs]`` float64 — right-hand side(s).
        trans: if ``True``, solve ``A^T x = b`` (the adjoint, used by
            :func:`lu_solve`'s VJP); otherwise ``A x = b``.

    Returns:
        ``x`` with the same shape as ``b``.

    Note:
        Under ``jax.vmap``, ``vmap(lu_solve_factor, in_axes=(None, 0))`` reuses
        one factor across a batch of RHS — the key Krylov-recurrence shape (one
        factor, ``m+1`` solves), run as one multi-column solve.
        ``vmap(lu_factor)`` followed by ``vmap(lu_solve_factor)`` (both batched)
        produces one factor per batch element. The two nest in either order, as
        one native call.
    """
    _require_x64()
    token = jnp.asarray(token, jnp.int64)
    b = jnp.asarray(b, jnp.float64)
    if token.shape != (2,):
        raise ValueError(f"token must be int64[2], got shape {token.shape}")
    if b.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b.shape}")
    key = 1 if trans else 0
    dispatch = _LU_SF_DISPATCH.get(key)
    if dispatch is None:
        dispatch = _LU_SF_DISPATCH[key] = _compiled(_make_lu_solve_factor_dispatch(key))
    return dispatch(token, b)


def _lu_logdet_factor_ffi(token):
    return _token_logdet_call(
        "sparsax_lu_logdet_factor_f64", "sparsax_lu_logdet_factor_batched_f64"
    )(token)


def lu_logdet_factor(token):
    """Return ``log|det(A)|`` from a pre-computed KLU factor (no refactor).

    Reads the ``U`` diagonal from the factor held in ``token`` (from
    :func:`lu_factor``); ``O(n)`` cost. Not differentiable.

    Args:
        token: ``Factor`` from :func:`lu_factor`.

    Returns:
        Scalar float64 ``log(abs(det(A)))``.

    Note:
        The logdet is computed from the held factor's ``U`` diagonal at call
        time (no caching on the token, since KLU factors are shared objects).
        Under ``vmap`` over a batch of tokens it routes to the batched handler
        (one logdet per chain).
    """
    _require_x64()
    token = jnp.asarray(token, jnp.int64)
    if token.shape != (2,):
        raise ValueError(f"token must be int64[2], got shape {token.shape}")
    return _lu_logdet_factor_ffi(token)


# --- UMFPACK: the second sparse-LU backend for non-symmetric A --------------
#
# Same shape as the KLU functions above — COO in, pattern-keyed symbolic cache,
# a cache of numeric factors, one native call per vmap batch — but backed by
# SuiteSparse UMFPACK instead of KLU. Which of the two is faster depends on how
# dense the graph is, and the difference is large in both directions:
#
#   - KLU has a third stage UMFPACK lacks (klu_analyze -> klu_factor ->
#     klu_refactor), whose refactor reuses the symbolic analysis *and the pivot
#     ordering*, so a refactor at a new rho is pure numeric work. That saves
#     74-86% of a full factorization while the graph is sparse.
#   - UMFPACK re-pivots inside every numeric() call (it is multifrontal with
#     partial pivoting, so the pivot sequence depends on the values), but it is
#     frontal and uses BLAS3, where KLU is a scalar circuit-simulation code with
#     no supernodal path. Once fronts get wide, that wins by a lot.
#
# Measured on distance-band graphs at n = 3,000, KLU wins ~4-5x at mean degree
# <= 8 and loses 3.5-8.6x above ~25. But the crossover moves with n — mean
# degree ~30 at n = 1,500 falling to ~15 at n = 12,000 — so a hardcoded degree
# threshold is wrong at both ends. lu_backend routes on KLU's flops per factor
# entry instead, which depends on the pattern alone.
#
# umf_logdet reads log|det(A)| straight out of umfpack_*_get_determinant, which
# returns the determinant in mantissa/exponent form (det = Mx * 10^Ex). KLU
# exposes no equivalent, so lu_logdet reconstructs the same number as a sum of n
# logarithms off the U diagonal and the row scale factors — overflow-safe too,
# but carrying rounding accumulated over n terms.


def _umf_solve_batched(Ai, Aj, Ax, b, trans):
    call = jax.ffi.ffi_call(
        "sparsax_umf_solve_batched_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
    )
    return call(Ai, Aj, Ax, b, trans=np.int64(trans))


_UMF_DISPATCH = {}


def _make_umf_dispatch(trans):
    @jax.custom_batching.custom_vmap
    def dispatch(Ai, Aj, Ax, b):
        call = jax.ffi.ffi_call(
            "sparsax_umf_solve_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
        )
        return call(Ai, Aj, Ax, b, trans=np.int64(trans))

    @dispatch.def_vmap
    def _dispatch_vmap(axis_size, in_batched, Ai, Aj, Ax, b):
        Ai_batched, Aj_batched, Ax_batched, b_batched = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_batched, Aj_batched)
        if not Ax_batched and not b_batched:
            return dispatch(Ai, Aj, Ax, b), False
        if not Ax_batched:
            return _solve_as_columns(lambda r: dispatch(Ai, Aj, Ax, r), b), True
        if not b_batched:
            b = jnp.broadcast_to(b, (axis_size,) + b.shape)
        return _nestable(_umf_solve_batched, trans)(Ai, Aj, Ax, b), True

    return dispatch


def _umf_solve_ffi(Ai, Aj, Ax, b, trans):
    dispatch = _UMF_DISPATCH.get(trans)
    if dispatch is None:
        dispatch = _UMF_DISPATCH[trans] = _compiled(_make_umf_dispatch(trans))
    return dispatch(Ai, Aj, Ax, b)


@_compiled
def _umf_solve_general(Ai, Aj, Ax, b):
    # Same AD as lu_solve, with UMFPACK's transpose solve on the cached factor.
    return _implicit_solve(
        Ai,
        Aj,
        Ax,
        b,
        solve=lambda Ax_, r: _umf_solve_ffi(Ai, Aj, Ax_, r, 0),
        transpose_solve=lambda Ax_, r: _umf_solve_ffi(Ai, Aj, Ax_, r, 1),
    )


def umf_solve(Ai, Aj, Ax, b):
    """Solve ``A x = b`` for a general (non-symmetric) sparse ``A`` via UMFPACK.

    Interchangeable with :func:`lu_solve` — same arguments, same result, same
    JIT/vmap/AD behaviour — but routed through SuiteSparse UMFPACK's
    multifrontal LU rather than KLU. Prefer it when the graph is dense enough
    that KLU's pivot-ordering reuse has stopped paying (see the module notes:
    KLU wins several-fold on contiguity-style graphs, UMFPACK wins several-fold
    once mean degree passes roughly 15-30, with the crossover falling as ``n``
    grows). :func:`lu_backend` chooses between them from the pattern.

    Args:
        Ai: ``[n_nz]`` int32 — COO row indices.
        Aj: ``[n_nz]`` int32 — COO column indices. As for :func:`lu_solve`, the
            full matrix is used (no upper-triangle folding).
        Ax: ``[n_nz]`` float64 — COO values. Duplicates are summed.
        b: ``[n]`` or ``[n, n_rhs]`` float64 — right-hand side(s).

    Returns:
        ``x`` with the same shape as ``b``.

    Raises:
        Exception: if ``A`` is singular or holds a non-finite value (raised by
            the XLA runtime with the UMFPACK status in the message).
            ``set_options(on_failure="nan")`` returns NaN instead.

    Note:
        Iterative refinement is off (UMFPACK's default is two steps), so a
        solve costs the same triangular work as its KLU counterpart and the two
        backends can be timed against each other fairly.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    b = jnp.asarray(b, jnp.float64)
    if b.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b.shape}")
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )

    return _umf_solve_general(Ai, Aj, Ax, b)


def umf_solve_bcoo(A, b):
    """:func:`umf_solve` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return umf_solve(Ai, Aj, Ax, b)


def _umf_logdet_ffi(Ai, Aj, Ax, n):
    return _matrix_call(
        "sparsax_umf_logdet_f64",
        "sparsax_umf_logdet_batched_f64",
        n,
        lambda _: (),
        jnp.float64,
    )(Ai, Aj, Ax)


def umf_logdet(Ai, Aj, Ax, n):
    """Log-determinant of a general (non-symmetric) sparse matrix via UMFPACK.

    The UMFPACK counterpart of :func:`lu_logdet`, and the reason this backend
    carries a logdet at all: ``umfpack_*_get_determinant`` returns the
    determinant of ``A`` directly from the LU factors and permutations, in
    mantissa/exponent form. :func:`lu_logdet` has to reconstruct the same
    quantity from ``U``'s diagonal and the row scale factors as a sum of ``n``
    logarithms; both are overflow-safe, but UMFPACK's accumulates no rounding
    over ``n`` terms and is the more accurate at large ``n``. This is the SAR
    Jacobian ``log|I - rho W|`` for a directed ``W``.

    Shares the per-pattern factor cache with :func:`umf_solve`, so an
    ``umf_solve`` and an ``umf_logdet`` at identical values factorize once.

    Not differentiable — the non-symmetric logdet gradient is the full selected
    inverse, which neither LU backend exposes. Use :func:`logdet` for symmetric
    ``A`` when a gradient is needed.

    Args:
        Ai, Aj: ``[n_nz]`` int32 — COO row/column indices (full matrix, no
            upper-triangle folding).
        Ax: ``[n_nz]`` float64 — COO values. Duplicates are summed.
        n: matrix dimension (static Python int).

    Returns:
        Scalar float64 ``log(abs(det(A)))``.

    Raises:
        Exception: if ``A`` is singular or holds a non-finite value.
            ``set_options(on_failure="nan")`` returns NaN instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    return _umf_logdet_ffi(Ai, Aj, Ax, int(n))


def umf_slogdet(Ai, Aj, Ax, n):
    """Sign and log-absolute-determinant of a sparse matrix via UMFPACK.

    The UMFPACK counterpart of :func:`lu_slogdet`, with the same arguments and
    results.  Not differentiable.

    Returns:
        ``(sign, logabsdet)``, each a float64 scalar; ``sign`` is 1.0 or -1.0.

    Raises:
        Exception: if ``A`` is singular or holds a non-finite value.
            ``set_options(on_failure="nan")`` returns NaN for both instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    out = _matrix_call(
        "sparsax_umf_slogdet_f64",
        "sparsax_umf_slogdet_batched_f64",
        int(n),
        lambda _: (2,),
        jnp.float64,
    )(Ai, Aj, Ax)
    return out[..., 0], out[..., 1]


def umf_rcond(Ai, Aj, Ax, n):
    """A cheap estimate of the reciprocal condition number of ``A``, via UMFPACK.

    The UMFPACK counterpart of :func:`lu_rcond`, with the same caveats: the
    smallest over the largest pivot, after UMFPACK's own row scaling, so a rough
    indicator and not comparable with other backends.  Not differentiable.

    Returns:
        Scalar float64 in ``[0, 1]``.

    Raises:
        Exception: if ``A`` is exactly singular or holds a non-finite value.
            ``set_options(on_failure="nan")`` returns NaN instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    return _matrix_call(
        "sparsax_umf_rcond_f64",
        "sparsax_umf_rcond_batched_f64",
        int(n),
        lambda _: (),
        jnp.float64,
    )(Ai, Aj, Ax)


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


def umf_logdet_bcoo(A):
    """:func:`umf_logdet` for a JAX ``BCOO`` matrix ``A``."""
    Ai, Aj, Ax = _bcoo_parts(A)
    return umf_logdet(Ai, Aj, Ax, A.shape[0])


def _umf_factor_ffi(Ai, Aj, Ax, n):
    return _matrix_call(
        "sparsax_umf_factor_f64",
        "sparsax_umf_factor_batched_f64",
        n,
        lambda _: (2,),
        jnp.int64,
    )(Ai, Aj, Ax)


def umf_factor(Ai, Aj, Ax, n):
    """Factor general (non-symmetric) ``A`` once via UMFPACK, return a token.

    The UMFPACK counterpart of :func:`lu_factor`. The token is an opaque
    ``int64[2]`` array carrying a strong reference to a UMFPACK numeric factor
    held in the extension's token table; pass it to :func:`umf_solve_factor` and
    :func:`umf_logdet_factor` to issue an unbounded sequence of solves and a
    logdet against the same factor. The per-pattern cache cannot evict the factor
    while the token is live.

    Not differentiable. Use :func:`umf_solve` when gradients are needed.

    Args:
        Ai, Aj: ``[n_nz]`` int32 — COO row/column indices (full matrix).
        Ax: ``[n_nz]`` float64 — COO values.
        n: matrix dimension (static Python int).

    Returns:
        An opaque ``int64[2]`` token. Not meant to be inspected; pass to
        :func:`umf_solve_factor` / :func:`umf_logdet_factor`.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    return _umf_factor_ffi(Ai, Aj, Ax, int(n))


_UMF_SF_DISPATCH = {}


def _make_umf_solve_factor_dispatch(trans):
    @jax.custom_batching.custom_vmap
    def dispatch(token, b):
        call = jax.ffi.ffi_call(
            "sparsax_umf_solve_factor_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
        )
        return call(token, b, trans=np.int64(trans))

    @dispatch.def_vmap
    def _dispatch_vmap(axis_size, in_batched, token, b):
        return _token_solve_vmap(
            dispatch,
            "sparsax_umf_solve_factor_batched_f64",
            "trans",
            trans,
            axis_size,
            in_batched,
            token,
            b,
        )

    return dispatch


def umf_solve_factor(token, b, trans=False):
    """Solve ``A x = b`` (or ``A^T x = b``) using a pre-computed UMFPACK factor.

    The UMFPACK counterpart of :func:`lu_solve_factor`. Reuses the numeric
    factor held in ``token`` (from :func:`umf_factor`): triangular solves only,
    no factorization. The factor is not consumed. Not differentiable.

    Args:
        token: token from :func:`umf_factor` (an opaque ``int64[2]`` array).
        b: ``[n]`` or ``[n, n_rhs]`` float64 — right-hand side(s).
        trans: if ``True``, solve ``A^T x = b`` (the adjoint); otherwise
            ``A x = b``.

    Returns:
        ``x`` with the same shape as ``b``.

    Note:
        ``vmap(umf_solve_factor, in_axes=(None, 0))`` reuses one factor across a
        batch of right-hand sides — the Krylov-recurrence shape (one factor,
        ``m+1`` solves), run as one multi-column solve. ``vmap(umf_factor)`` then
        ``vmap(umf_solve_factor)`` (both batched) gives one factor per batch
        element. The two nest in either order, as one native call.
    """
    _require_x64()
    token = jnp.asarray(token, jnp.int64)
    b = jnp.asarray(b, jnp.float64)
    if token.shape != (2,):
        raise ValueError(f"token must be int64[2], got shape {token.shape}")
    if b.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b.shape}")
    key = 1 if trans else 0
    dispatch = _UMF_SF_DISPATCH.get(key)
    if dispatch is None:
        dispatch = _UMF_SF_DISPATCH[key] = _compiled(
            _make_umf_solve_factor_dispatch(key)
        )
    return dispatch(token, b)


def _umf_logdet_factor_ffi(token):
    return _token_logdet_call(
        "sparsax_umf_logdet_factor_f64", "sparsax_umf_logdet_factor_batched_f64"
    )(token)


def umf_logdet_factor(token):
    """Return ``log|det(A)|`` from a pre-computed UMFPACK factor (no refactor).

    Reads the determinant off the factor held in ``token`` (from
    :func:`umf_factor`) with ``umfpack_*_get_determinant``. Not differentiable.

    Args:
        token: token from :func:`umf_factor`.

    Returns:
        Scalar float64 ``log(abs(det(A)))``.
    """
    _require_x64()
    token = jnp.asarray(token, jnp.int64)
    if token.shape != (2,):
        raise ValueError(f"token must be int64[2], got shape {token.shape}")
    return _umf_logdet_factor_ffi(token)


def _cache_size_code(n):
    # The native setters take a negative size to mean the default.
    return -1 if n is None else max(1, int(n))


def set_lu_cache_size(n):
    """Set how many KLU numeric factors are retained per sparsity pattern.

    The LU counterpart of :func:`set_num_cache_size`, with the same default and the
    same meaning of ``None``.
    """
    _cpp.set_lu_cache_size(_cache_size_code(n))


def set_umf_cache_size(n):
    """Set how many UMFPACK numeric factors are retained per sparsity pattern.

    The UMFPACK counterpart of :func:`set_num_cache_size`, with the same default and
    the same meaning of ``None``.
    """
    _cpp.set_umf_cache_size(_cache_size_code(n))


def set_num_cache_size(n):
    """Cap the value-keyed numeric-factor cache per CHOLMOD pattern.

    Every CHOLMOD call — :func:`solve`, :func:`logdet`, :func:`factor_solve`,
    :func:`factor` and the rest — takes its factor from a per-pattern cache keyed
    on ``Ax``, so a repeated call with identical values skips the factorization.
    When the cache is full the oldest entry is evicted. A token from
    :func:`factor` holds its own reference, so eviction never invalidates it;
    only :func:`clear_cache` does. Each entry is a whole Cholesky factor, so the
    cap bounds memory.

    A ``vmap(value_and_grad(logp))`` asks for each chain's factor several times, so
    it needs room for one factor per chain, or every solve and logdet within an
    evaluation refactors. By default the cache makes that room: it holds 32 factors
    per pattern, or a whole ``vmap`` batch if that is larger and the batch's factors
    take no more than 1 GiB together. The room stays until :func:`clear_cache` or a
    new size.

    Args:
        n: the most factors to hold per pattern, whatever the batch size, or
            ``None`` to restore the default.
    """
    _cpp.set_num_cache_size(_cache_size_code(n))


def set_token_cache_size(n):
    """Release a factor token once its backend has issued ``n`` newer ones (default 64).

    :func:`factor`, :func:`lu_factor` and :func:`umf_factor` return tokens that
    pin their numeric factor.  Tokens are plain arrays with no destructor, so
    sparsax keeps only each backend's newest and releases the rest; a
    released token raises a "stale factor token" error when used.  Hold a
    token across fewer than ``n`` newer factorizations of that backend, or raise
    ``n`` (at the cost of up to ``n`` resident factors).

    The tokens of one ``vmap(factor)`` do not count against each other, so a batch
    of any size is usable when it is returned.  They do count against earlier
    calls: to use ``k`` batches of ``B`` tokens together, ``n`` must exceed
    ``(k - 1) * B``.
    """
    _cpp.set_token_cache_size(int(n))


def _logdet_ffi(Ai, Aj, Ax, n):
    return _matrix_call(
        "sparsax_logdet_f64",
        "sparsax_logdet_batched_f64",
        n,
        lambda _: (),
        jnp.float64,
    )(Ai, Aj, Ax)


def _selinv_ffi(Ai, Aj, Ax, n):
    return _matrix_call(
        "sparsax_selinv_f64",
        "sparsax_selinv_batched_f64",
        n,
        lambda Ai_: Ai_.shape,
        jnp.float64,
    )(Ai, Aj, Ax)


# AD of logdet.  log|A| depends on Ax only through A: d log|A| = tr(A^{-1} dA), and
# for a stored upper-triangle value at (i, j), which sets both A_ij and A_ji, the
# sensitivity is (A^{-1})_ij + (A^{-1})_ji = 2 (A^{-1})_ij; a diagonal value
# contributes (A^{-1})_ii once; ignored lower-triangle entries get zero.
#
# The rule takes the pattern as an argument and must not close over it.  Under
# grad(jit(f)), a scan or a checkpoint, Ai and Aj are tracers, and they are dead by
# the time the backward pass runs.
@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _logdet_vjp(Ai, Aj, Ax, n):
    return _logdet_ffi(Ai, Aj, Ax, n)


def _logdet_fwd(Ai, Aj, Ax, n):
    return _logdet_ffi(Ai, Aj, Ax, n), (Ai, Aj, Ax)


def _logdet_bwd(n, saved, g):
    Ai, Aj, Ax = saved
    z = _selinv_ffi(Ai, Aj, Ax, n)
    return None, None, g * jnp.where(Ai == Aj, z, jnp.where(Ai < Aj, 2.0 * z, 0.0))


_logdet_vjp.defvjp(_logdet_fwd, _logdet_bwd)
_logdet_spd = _compiled(_logdet_vjp, static_argnames="n")


def rcond(Ai, Aj, Ax, n):
    """A cheap estimate of the reciprocal condition number of an SPD matrix.

    CHOLMOD's ``(min(diag(L)) / max(diag(L)))^2``: 1 is perfectly conditioned, and
    near 0 means nearly singular.  It reads the factor, so it costs nothing beyond
    the factorization, which it shares with :func:`solve`, but it is a rough
    indicator rather than a bound.  CHOLMOD does not scale the matrix, so a badly
    scaled matrix also scores low, and values are not comparable with
    :func:`lu_rcond`, which scales first.  Not differentiable.

    Args:
        Ai, Aj, Ax: COO matrix as in :func:`solve`.
        n: matrix dimension (static Python int).

    Returns:
        Scalar float64 in ``[0, 1]``.

    Raises:
        Exception: if the matrix is not positive definite.
            ``set_options(on_failure="nan")`` returns NaN instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError("Ai, Aj, Ax must be 1D with equal lengths")
    return _matrix_call(
        "sparsax_rcond_f64",
        "sparsax_rcond_batched_f64",
        int(n),
        lambda _: (),
        jnp.float64,
    )(Ai, Aj, Ax)


def selinv(Ai, Aj, Ax, n):
    """Selected inverse: entries of ``A^{-1}`` at ``A``'s sparsity pattern.

    Returns ``z`` with ``z[k] == (A^{-1})[Ai[k], Aj[k]]``, computed by
    Takahashi's recurrence on the Cholesky factor without ever forming the dense
    inverse: one dense block at a time on a supernodal factor, one column at a
    time on a simplicial one. Shares the factorization cache with :func:`solve`
    / :func:`logdet`.

    This is the quantity :func:`logdet`'s reverse-mode rule uses
    (``d log|A| / dA = A^{-1}``), exposed directly because the selected inverse
    is useful on its own — e.g. posterior marginal variances ``diag(A^{-1})`` of
    a Gaussian with precision ``A``, read off the ``Ai == Aj`` entries.

    Args:
        Ai, Aj, Ax: COO matrix as in :func:`solve`.
        n: matrix dimension (static Python int).

    Returns:
        ``[n_nz]`` float64, aligned with ``Ax``: ``A^{-1}`` at each COO position.
        Off-diagonal values are symmetric (``(A^{-1})[i, j] == (A^{-1})[j, i]``),
        so entries below the diagonal carry the same value as their transpose.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError("Ai, Aj, Ax must be 1D with equal lengths")
    return _selinv_ffi(Ai, Aj, Ax, int(n))


def logdet(Ai, Aj, Ax, n):
    """Log-determinant of a symmetric positive definite sparse matrix.

    Computed from the Cholesky factor's diagonal, sharing the factorization
    cache with :func:`solve`: a ``solve`` and a ``logdet`` with identical
    values factorize only once.

    Differentiable in ``Ax`` (reverse mode). Since ``d log|A| / dA = A^{-1}``,
    the gradient is the :func:`selinv` selected inverse at the COO positions
    (with off-diagonal entries doubled for the symmetric pair), so it costs one
    selected-inversion pass over the factor — no dense inverse. This makes
    ``logdet`` usable inside a JAX log-density for gradient-based inference
    (e.g. HMC/NUTS via numpyro/blackjax, or empirical-Bayes optimization of the
    matrix values), pairing with :func:`solve`'s VJP for the quadratic-form term.

    Args:
        Ai, Aj, Ax: COO matrix as in :func:`solve`.
        n: matrix dimension (static Python int).

    Returns:
        Scalar float64 ``log(det(A))``.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    n = int(n)

    return _logdet_spd(Ai, Aj, Ax, n)


# factor_solve dispatchers, cached by (mode_chain, chain_lens, want_logdet, n).
_FS_DISPATCH = {}


def _make_factor_solve_dispatch(mode_chain, chain_lens, want_logdet, n):
    attrs = {
        "mode_chain": np.asarray(mode_chain, np.int64),
        "chain_lens": np.asarray(chain_lens, np.int64),
        "want_logdet": np.int64(1 if want_logdet else 0),
        "n": np.int64(n),
    }

    def native(target, Ai, Aj, Ax, bs):
        shapes = [jax.ShapeDtypeStruct(b.shape, b.dtype) for b in bs]
        if want_logdet:
            shapes.append(jax.ShapeDtypeStruct(Ax.shape[:-1], jnp.float64))
        return tuple(jax.ffi.ffi_call(target, shapes)(Ai, Aj, Ax, *bs, **attrs))

    def spread(axis_size, x, is_batched):
        return x if is_batched else jnp.broadcast_to(x, (axis_size,) + x.shape)

    @jax.custom_batching.custom_vmap
    def batched(Ai, Aj, Ax, bs):
        return native("sparsax_factor_solve_batched_f64", Ai, Aj, Ax, bs)

    @batched.def_vmap
    def _batched_vmap(axis_size, in_batched, Ai, Aj, Ax, bs):
        # An outer vmap merges into the batch axis, as in _nestable.
        Ai_b, Aj_b, Ax_b, bs_b = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_b, Aj_b)
        Ax = spread(axis_size, Ax, Ax_b)
        bs = [spread(axis_size, b, bb) for b, bb in zip(bs, bs_b)]
        outer, inner = Ax.shape[:2]
        outs = batched(
            Ai,
            Aj,
            Ax.reshape((outer * inner,) + Ax.shape[2:]),
            tuple(b.reshape((outer * inner,) + b.shape[2:]) for b in bs),
        )
        outs = tuple(x.reshape((outer, inner) + x.shape[1:]) for x in outs)
        return outs, (True,) * len(outs)

    @jax.custom_batching.custom_vmap
    def dispatch(Ai, Aj, Ax, bs):
        return native("sparsax_factor_solve_f64", Ai, Aj, Ax, bs)

    @dispatch.def_vmap
    def _dispatch_vmap(axis_size, in_batched, Ai, Aj, Ax, bs):
        Ai_b, Aj_b, Ax_b, bs_b = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_b, Aj_b)
        Ax = spread(axis_size, Ax, Ax_b)
        bs = tuple(spread(axis_size, b, bb) for b, bb in zip(bs, bs_b))
        outs = batched(Ai, Aj, Ax, bs)
        return outs, (True,) * len(outs)

    return dispatch


def factor_solve(Ai, Aj, Ax, rhs, want_logdet=False, n=None):
    """Factor ``A`` once, then run several solve *chains* from that one factor.

    This is the "factor once, do everything" primitive: ``A`` (the COO matrix)
    is factored a single time and every requested solve — plus an optional
    ``logdet`` — is served from that factor. Under ``jax.vmap`` it lowers to one
    batched FFI call that factors **once per batch element** regardless of how
    many chains are requested, which is the key win for Gibbs sweeps that
    otherwise pay for the same factorization several times (mean, sample, and
    density all need it).

    Each entry of ``rhs`` is ``(b, modes)`` where ``modes`` is a single
    ``MODE_*`` code or a sequence of them applied left to right — a chain. For a
    chain ``[m0, m1, ...]`` the result is ``... m1(m0(b))``. Examples:

    - posterior mean ``A^{-1} b``: ``(b, MODE_A)``
    - a draw's factor part ``P' L^{-T} z``: ``(z, [MODE_LT, MODE_PT])``

    Args:
        Ai, Aj, Ax: COO of the SPD matrix ``A``, as in :func:`solve`.
        rhs: list of ``(b, modes)``. Each ``b`` is ``[n]`` or ``[n, n_rhs]``.
        want_logdet: if ``True``, also return ``log|A|`` from the same factor.
        n: matrix dimension. Inferred from ``rhs[0]`` when omitted; required if
            ``rhs`` is empty (logdet only).

    Returns:
        A list ``xs`` of solutions, one per ``rhs`` entry, each matching its
        ``b``'s shape. If ``want_logdet`` is set, returns ``(xs, logdet)``.

    Note:
        This primitive has no autodiff rule. Use :func:`solve` /
        :func:`logdet`, which define VJPs, when you need gradients.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError("Ai, Aj, Ax must be 1D with equal lengths")

    bs, chain_lens, mode_chain = [], [], []
    for entry in rhs:
        b, modes = entry
        b = jnp.asarray(b, jnp.float64)
        if b.ndim not in (1, 2):
            raise ValueError(f"each rhs must be 1D or 2D, got shape {b.shape}")
        if isinstance(modes, (int, np.integer)):
            modes = (int(modes),)
        else:
            modes = tuple(int(m) for m in modes)
        if any(m < 0 or m > 8 for m in modes):
            raise ValueError(f"invalid solve mode in chain {modes}")
        bs.append(b)
        chain_lens.append(len(modes))
        mode_chain.extend(modes)

    if n is None:
        if not bs:
            raise ValueError("n must be given when rhs is empty")
        n = int(bs[0].shape[0])
    n = int(n)

    key = (tuple(mode_chain), tuple(chain_lens), bool(want_logdet), n)
    dispatch = _FS_DISPATCH.get(key)
    if dispatch is None:
        dispatch = _FS_DISPATCH[key] = _compiled(_make_factor_solve_dispatch(*key))

    outs = list(dispatch(Ai, Aj, Ax, tuple(bs)))
    if want_logdet:
        return outs[:-1], outs[-1]
    return outs


def sample_gaussian(Ai, Aj, Ax, b, z, want_logdet=False):
    """Draw ``eta ~ N(A^{-1} b, A^{-1})`` from a single factorization of ``A``.

    The Gibbs Gaussian-conditional step in one factorization: the posterior
    mean ``A^{-1} b`` and the correlated draw share one Cholesky factor. With
    ``A = P' L L' P``, a sample is ``eta = mean + P' L^{-T} z`` for
    ``z ~ N(0, I)``, since ``Cov(P' L^{-T} z) = A^{-1}``. Built on
    :func:`factor_solve`, so under ``vmap`` it factors once per element.

    Args:
        Ai, Aj, Ax: COO of the SPD precision matrix ``A``.
        b: ``[n]`` or ``[n, n_rhs]`` — mean numerator (posterior mean is
            ``A^{-1} b``).
        z: standard-normal draw with the same shape as ``b``.
        want_logdet: if ``True``, also return ``log|A|``.

    Returns:
        ``(eta, mean)``, or ``(eta, mean, logdet)`` if ``want_logdet``.
    """
    xs = factor_solve(
        Ai,
        Aj,
        Ax,
        [(b, MODE_A), (z, (MODE_LT, MODE_PT))],
        want_logdet=want_logdet,
    )
    if want_logdet:
        (mean, w), ld = xs
        return mean + w, mean, ld
    mean, w = xs
    return mean + w, mean


# --- factor / solve_factor / logdet_factor: hold a numeric factor open ------
#
# These three primitives give an explicit, guaranteed way to hold a CHOLMOD
# numeric factor open and issue an unbounded sequence of solves + a logdet
# against it, without re-hashing Ax or refactoring on each call. ``factor_solve``
# fuses a fixed set of solves into one call; the token-based API expresses the
# *recurrence* case (V_{j+1} = A^{-1}(G V_j), a shift-invert Krylov basis) where
# the next solve's RHS depends on the previous solve's output.
#
# The token is an opaque ``int64[2]`` array carried as XLA state. Under
# ``jax.vmap`` it composes naturally: ``vmap(factor)`` factors each batch
# element once, and ``vmap(solve_factor, in_axes=(None, 0))`` reuses one factor
# across a batch of RHS — the key Krylov-recurrence shape (one factor, m+1
# solves). The token is not differentiable; use :func:`solve` /
# :func:`logdet` when gradients are needed.


def _factor_ffi(Ai, Aj, Ax, n):
    # vmap(factor) gives each batch element its own factor and token: one factor
    # per chain, matching factor_solve's per-element factorization.
    return _matrix_call(
        "sparsax_factor_f64",
        "sparsax_factor_batched_f64",
        n,
        lambda _: (2,),
        jnp.int64,
    )(Ai, Aj, Ax)


def factor(Ai, Aj, Ax, n):
    """Factor SPD ``A`` once, returning a reusable factor token.

    The token is an opaque ``int64[2]`` array carrying a reference to a
    CHOLMOD numeric factor held in the extension's cache. Pass it to
    :func:`solve_factor` and :func:`logdet_factor` to issue an unbounded
    sequence of solves and a logdet against the same factor — no refactoring
    and no per-call re-hash of ``Ax``.

    This is the "hold the factor open" primitive that :func:`factor_solve`
    cannot express: a recurrence ``V_{j+1} = A^{-1}(G V_j)`` (a shift-invert
    Krylov basis) needs the previous solve's output as the next solve's input,
    which a single fused call cannot represent. With a token, the basis build
    is a ``lax.fori_loop`` of :func:`solve_factor` calls against one ``factor``.

    The token is not differentiable. Use :func:`solve` / :func:`logdet`
    when gradients are needed.

    Args:
        Ai, Aj: ``[n_nz]`` int32 — COO pattern (upper triangle, ``Ai <= Aj``).
        Ax: ``[n_nz]`` float64 — COO values.
        n: matrix dimension (static Python int).

    Returns:
        ``Factor`` — an opaque ``int64[2]`` token. Not meant to be inspected;
        pass to :func:`solve_factor` / :func:`logdet_factor`.

    Note:
        Repeated ``factor`` calls with identical ``Ax`` reuse a cached numeric
        factor (no refactoring). The cache is per sparsity pattern; call
        :func:`clear_cache` to drop all factors and invalidate outstanding
        tokens.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    return _factor_ffi(Ai, Aj, Ax, int(n))


# One custom_vmap-wrapped dispatcher per solve mode: unbatched normally, but
# under vmap it routes to the batched handler so the batch loop runs in C++.
# This mirrors the solve() dispatcher and lets vmap over b (one factor, many
# RHS) reuse the token without per-iteration Python dispatch.
_SF_DISPATCH = {}


def _make_solve_factor_dispatch(mode):
    @jax.custom_batching.custom_vmap
    def dispatch(token, b):
        call = jax.ffi.ffi_call(
            "sparsax_solve_factor_f64", jax.ShapeDtypeStruct(b.shape, b.dtype)
        )
        return call(token, b, mode=np.int64(mode))

    @dispatch.def_vmap
    def _dispatch_vmap(axis_size, in_batched, token, b):
        return _token_solve_vmap(
            dispatch,
            "sparsax_solve_factor_batched_f64",
            "mode",
            mode,
            axis_size,
            in_batched,
            token,
            b,
        )

    return dispatch


def solve_factor(token, b, mode=MODE_A):
    """Solve ``A x = b`` using a pre-computed factor (no refactor).

    Reuses the numeric factor held in ``token`` (from :func:`factor`); costs
    ``O(nnz(L) * n_rhs)`` triangular solves, no factorization. The factor is not
    consumed — call :func:`solve_factor` as many times as needed against the
    same token.

    Not differentiable. Use :func:`solve` when gradients are needed.

    Args:
        token: ``Factor`` from :func:`factor` (an opaque ``int64[2]`` array).
        b: ``[n]`` or ``[n, n_rhs]`` float64 — right-hand side(s).
        mode: which factor-part system to solve (``MODE_A`` by default), one of
            the ``MODE_*`` constants, matching :func:`solve`.

    Returns:
        ``x`` with the same shape as ``b``.

    Note:
        Under ``jax.vmap``, ``vmap(solve_factor, in_axes=(None, 0))`` reuses one
        factor across a batch of RHS — the key Krylov-recurrence shape (one
        factor, ``m+1`` solves), run as one multi-column solve. ``vmap(factor)``
        followed by ``vmap(solve_factor)`` (both batched) produces one factor per
        batch element, matching :func:`factor_solve`'s batch semantics. The two
        nest in either order, as one native call.
    """
    _require_x64()
    token = jnp.asarray(token, jnp.int64)
    b = jnp.asarray(b, jnp.float64)
    if token.shape != (2,):
        raise ValueError(f"token must be int64[2], got shape {token.shape}")
    if b.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b.shape}")
    dispatch = _SF_DISPATCH.get(mode)
    if dispatch is None:
        dispatch = _SF_DISPATCH[mode] = _compiled(_make_solve_factor_dispatch(mode))
    return dispatch(token, b)


def _logdet_factor_ffi(token):
    return _token_logdet_call(
        "sparsax_logdet_factor_f64", "sparsax_logdet_factor_batched_f64"
    )(token)


def logdet_factor(token):
    """Return ``log|A|`` from a pre-computed factor (no refactor).

    Reads the Cholesky diagonal from the factor held in ``token`` (from
    :func:`factor`); ``O(n)`` cost. Not differentiable.

    Args:
        token: ``Factor`` from :func:`factor`.

    Returns:
        Scalar float64 ``log(det(A))``.

    Note:
        The logdet is computed at :func:`factor` time and cached on the token,
        so this call is essentially free. Under ``vmap`` over a batch of tokens
        it routes to the batched handler (one logdet per chain).
    """
    _require_x64()
    token = jnp.asarray(token, jnp.int64)
    if token.shape != (2,):
        raise ValueError(f"token must be int64[2], got shape {token.shape}")
    return _logdet_factor_ffi(token)


def update_solve(Ai, Aj, Ax, C, b, downdate=False, mode=MODE_A, return_logdet=False):
    """Solve ``(A ± C C') x = b`` via a rank-k update of ``A``'s factor.

    ``A`` (the COO matrix) is factored once and cached; each call rebuilds a
    working copy of that factor, applies CHOLMOD's ``cholmod_updown`` for the
    low-rank term ``C C'``, and solves. When ``A`` is held fixed and only the
    low-rank term ``C`` varies, this is much cheaper than assembling and
    refactoring ``A ± C C'`` from scratch (``O(k·nnz(L))`` vs. a full
    factorization). The cached factor of ``A`` is never mutated.

    Args:
        Ai, Aj, Ax: COO of the symmetric positive definite base matrix ``A``,
            as in :func:`solve`.
        C: ``[n]`` or ``[n, k]`` float64 — the rank-k update columns. A 1D
            ``C`` is treated as a single column (rank-1). May be sparse in
            content (explicit zeros are dropped before the update).
        b: ``[n]`` or ``[n, n_rhs]`` float64 — right-hand side(s).
        downdate: if ``True`` solve ``(A - C C') x = b`` (downdate); otherwise
            ``(A + C C') x = b`` (update).
        mode: solve mode, as in :func:`solve`.
        return_logdet: if ``True`` also return ``log|A ± C C'|`` (computed from
            the same updated factor, so it is essentially free).

    Returns:
        ``x`` with the same shape as ``b``, or ``(x, logdet)`` if
        ``return_logdet`` is set.

    Raises:
        Exception: if ``A`` is not positive definite, or a downdate drives the
            updated matrix indefinite.
            ``set_options(on_failure="nan")`` returns NaN instead.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    C = jnp.asarray(C, jnp.float64)
    b = jnp.asarray(b, jnp.float64)
    if C.ndim == 1:
        C = C[:, None]
    if C.ndim != 2:
        raise ValueError(f"C must be 1D or 2D (n, k), got shape {C.shape}")
    if b.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b.shape}")
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError("Ai, Aj, Ax must be 1D with equal lengths")

    call = jax.ffi.ffi_call(
        "sparsax_updown_solve_f64",
        (
            jax.ShapeDtypeStruct(b.shape, b.dtype),
            jax.ShapeDtypeStruct((), jnp.float64),
        ),
        vmap_method="sequential",
    )
    x, ld = call(
        Ai,
        Aj,
        Ax,
        C,
        b,
        mode=np.int64(mode),
        downdate=np.int64(1 if downdate else 0),
    )
    return (x, ld) if return_logdet else x


# argmax_logprob's draw schemes, as the number of leading GHK steps that take
# scrambled Sobol points.  256 is the size of the direction-number table.
_ARGMAX_SOBOL_DIMS = {"iid": 0, "sobol": 256}


def _argmax_logprob_ffi(
    Ai, Aj, Ax, mean, chosen, competitors, keys, n_draws, seed, want_grad, sobol_dims
):
    n_paths, n = mean.shape
    call = jax.ffi.ffi_call(
        "sparsax_argmax_logprob_f64",
        (
            jax.ShapeDtypeStruct((n_paths,), jnp.float64),
            jax.ShapeDtypeStruct((n_paths, n) if want_grad else (0,), jnp.float64),
        ),
        vmap_method="sequential",
    )
    return call(
        Ai,
        Aj,
        Ax,
        mean,
        chosen,
        competitors,
        keys,
        n_draws=np.int64(n_draws),
        seed=np.int64(seed),
        want_grad=np.int64(1 if want_grad else 0),
        sobol_dims=np.int64(sobol_dims),
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(7, 8, 9))
def _argmax_logprob(
    mean, Ai, Aj, Ax, chosen, competitors, keys, n_draws, seed, sobol_dims
):
    return _argmax_logprob_ffi(
        Ai, Aj, Ax, mean, chosen, competitors, keys, n_draws, seed, False, sobol_dims
    )[0]


def _argmax_logprob_fwd(
    mean, Ai, Aj, Ax, chosen, competitors, keys, n_draws, seed, sobol_dims
):
    # symbolic_zeros: each differentiable argument arrives as .value + .perturbed.
    if Ax.perturbed:
        raise ValueError(
            "sparsax.argmax_logprob has no derivative with respect to Ax, and a "
            "zero would be wrong.  To hold A fixed while differentiating the "
            "means, pass jax.lax.stop_gradient(Ax).  For a parameter of A, "
            "difference the log-probability in that parameter: the draws are "
            "fixed, so it is smooth."
        )
    logp, grad = _argmax_logprob_ffi(
        Ai.value,
        Aj.value,
        Ax.value,
        mean.value,
        chosen.value,
        competitors.value,
        keys.value,
        n_draws,
        seed,
        True,
        sobol_dims,
    )
    return logp, grad


def _argmax_logprob_bwd(n_draws, seed, sobol_dims, grad, ct):
    # Only ``mean`` is differentiable; _argmax_logprob_fwd rejects a perturbed ``Ax``.
    if isinstance(ct, jax.custom_derivatives.SymbolicZero):
        return (None,) * 7
    return (ct[:, None] * grad, None, None, None, None, None, None)


_argmax_logprob.defvjp(_argmax_logprob_fwd, _argmax_logprob_bwd, symbolic_zeros=True)


def argmax_logprob(
    Ai,
    Aj,
    Ax,
    mean,
    chosen,
    competitors=None,
    n_draws=128,
    seed=0,
    keys=None,
    draws="sobol",
):
    """Log-probability that ``chosen`` is the largest component of a sparse-precision Gaussian.

    For ``x ~ N(mean, A^{-1})`` with ``A`` the SPD *precision*, returns
    ``log P(argmax_k x_k = chosen)``: the choice probability of a multinomial
    probit whose utilities form a Gaussian Markov random field (a spatial
    multinomial probit, say, with ``A = (I - ρW)'(I - ρW)``).  It is estimated
    by the GHK simulator, run on the sparse factor of ``A`` rather than on the
    dense covariance of the utility differences, so a draw costs
    ``O(nnz(L))`` rather than ``O(n^2)``: the differences' precision is
    ``A_{-j,-j} - v v'/c`` (``v = (A 1)_{-j}``, ``c = 1'A1``), and the rank-one
    term has a closed-form factor.

    ``A`` must be symmetric positive definite, but the model behind it need
    not be symmetric: for a SAR with any weights ``W``, directed or not,
    ``A = M'M`` with ``M = I - ρW`` is SPD whenever ``M`` is nonsingular, so
    CHOLMOD always applies and no LU backend is needed.  The same cached
    factor gives the means: ``M^{-1} X β = A^{-1} M' X β``, one
    :func:`solve`.

    The estimate is unbiased for the probability (so slightly biased low for
    its log, by about half the relative variance), and its variance depends on
    the order in which the alternatives are drawn: those most likely to beat
    ``chosen`` should come first.  Pass them as ``competitors``, e.g. the
    ``K ≈ 10-30`` alternatives with the largest ``mean``; they are moved to the
    end of the elimination order (``cholmod_rowdel`` plus a dense ``K x K``
    block) while everything else keeps the fill-reducing order.  Without them,
    variance grows quickly with ``n``.

    The first 256 steps of each path take scrambled Sobol points rather than
    independent draws, competitors first.  Nested uniform scrambling, keyed on
    ``(seed, keys[p])``, keeps each point uniform on the cube, so the estimate
    stays unbiased and each decision-maker's points are independent of the
    others'.  At ``n = 4,900`` with 30 competitors and 128 draws, the median
    variance of the log-probability fell 34x when the means spread widely across
    alternatives and 2.2x when they were nearly flat, for about 5% more time, and
    up to about 30% more on small problems, where more of the steps are scrambled.
    Keep ``n_draws`` a power of two, which is where the points balance.

    Draws are a fixed function of ``(seed, keys[p], draw, step)``, so repeated
    calls reproduce them and the result is a smooth function of ``mean``, as
    simulated maximum likelihood needs; the competitor lists fix the variable
    order, so hold them fixed while optimizing.  All paths share one cached
    factorization of ``A`` and run in parallel (``SPARSAX_NUM_THREADS``).

    Differentiable in ``mean`` by reverse mode (``jax.grad``, ``jax.vjp``): the
    handler computes ``d logp / d mean`` with a reverse sweep through the
    recursion, at about the cost of the forward pass.  There is no derivative
    with respect to ``A``, so a gradient that flows through ``Ax`` raises
    ``ValueError``: wrap ``Ax`` in ``jax.lax.stop_gradient`` to hold it fixed,
    or difference in the parameter of ``A`` (the draws are fixed, so the
    log-probability is smooth in it).  There is no forward-mode rule.

    Memory: each worker thread holds about ``2 * n * n_draws`` float64 values
    of per-draw state (``4 * n * n_draws`` with gradients), e.g. 8 MB at
    ``n = 5000`` and 100 draws.

    Args:
        Ai, Aj, Ax: COO of the SPD precision ``A``, as in :func:`solve`.
        mean: ``[n]`` or ``[n_paths, n]`` float64 — means of ``x``.
        chosen: int or ``[n_paths]`` int — the index whose maximality is scored.
        competitors: ``None`` or ``[n_paths, K]`` int — per path, the indices to
            draw first, most competitive first; ``-1`` marks an unused slot.
            Must not contain ``chosen`` or repeat an index.
        n_draws: GHK draws per path (static); a power of two suits ``"sobol"``.
        seed: integer seed (static).
        keys: ``None`` or ``[n_paths]`` int — per-path keys for the draws
            (default ``arange(n_paths)``).  Give each decision-maker a stable
            key to keep their draws fixed across calls and batchings.
        draws: ``"sobol"`` (default) or ``"iid"``, independent draws throughout
            (static).

    Returns:
        ``[n_paths]`` float64 log-probabilities, or a scalar for 1D ``mean``.
    """
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError("Ai, Aj, Ax must be 1D with equal lengths")
    mean = jnp.asarray(mean, jnp.float64)
    single = mean.ndim == 1
    if single:
        mean = mean[None, :]
    if mean.ndim != 2:
        raise ValueError(f"mean must be 1D or 2D, got shape {mean.shape}")
    n_paths = mean.shape[0]
    chosen = jnp.broadcast_to(jnp.asarray(chosen, jnp.int32), (n_paths,))
    if competitors is None:
        competitors = jnp.zeros((n_paths, 0), jnp.int32)
    competitors = jnp.asarray(competitors, jnp.int32)
    if competitors.ndim == 1:
        competitors = competitors[None, :]
    if competitors.ndim != 2 or competitors.shape[0] != n_paths:
        raise ValueError(
            f"competitors must have shape (n_paths, K), got {competitors.shape}"
        )
    keys = (
        jnp.arange(n_paths, dtype=jnp.int64)
        if keys is None
        else jnp.broadcast_to(jnp.asarray(keys, jnp.int64), (n_paths,))
    )
    if int(n_draws) < 1:
        raise ValueError("n_draws must be >= 1")
    if draws not in _ARGMAX_SOBOL_DIMS:
        raise ValueError(f"draws must be one of {sorted(_ARGMAX_SOBOL_DIMS)}")
    sobol_dims = _ARGMAX_SOBOL_DIMS[draws]
    if sobol_dims and int(n_draws) > 2**32:
        raise ValueError("the Sobol sequence has at most 2**32 points")
    out = _argmax_logprob(
        mean,
        Ai,
        Aj,
        Ax,
        chosen,
        competitors,
        keys,
        int(n_draws),
        int(seed),
        sobol_dims,
    )
    return out[0] if single else out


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


def set_options(*, supernodal=None, on_failure=None, ordering=None):
    """Configure sparsax for this process.  An option left out keeps its value.

    Args:
        supernodal: ``"auto"`` (CHOLMOD decides, the initial value),
            ``"simplicial"`` (faster triangular solves on very sparse matrices),
            or ``"supernodal"`` (BLAS-based, faster factorization on denser
            problems). Clears the factorization cache so the setting applies
            to all patterns.
        on_failure: what a factorization that fails on the numbers does, in
            every backend and in the PyTensor frontend: the matrix is not
            positive definite, or it is singular, or a value is not finite.
            ``"raise"`` (the initial value) raises an error, which aborts the
            whole computation, ``vmap`` batch included.  ``"nan"`` returns NaN for
            the failed element and leaves the others alone, so a sampler can
            reject the proposal and its other chains carry on: gradients and
            tokens from a failed factorization are NaN too.  Other errors, such as
            bad arguments or a stale token, always raise.  It takes effect at
            once, in functions already compiled, and leaves the caches alone.
        ordering: the fill-reducing ordering behind CHOLMOD's analysis.
            ``"auto"`` (the initial value) lets CHOLMOD try AMD and turn to METIS
            when AMD's fill looks poor.  ``"amd"``, ``"metis"`` and ``"nesdis"``
            use that ordering, and ``"best"`` tries all three and keeps the
            cheapest.  Only the speed changes, never the answers.  Clears the
            factorization cache, like ``supernodal``.  KLU and UMFPACK keep their
            own orderings.
    """
    if supernodal is not None:
        codes = {"simplicial": 0, "auto": 1, "supernodal": 2}
        if supernodal not in codes:
            raise ValueError(f"supernodal must be one of {sorted(codes)}")
    if on_failure not in (None, "raise", "nan"):
        raise ValueError('on_failure must be "raise" or "nan"')
    # Negative codes are sparsax's own; the rest are CHOLMOD_AMD and so on.
    orderings = {"auto": -1, "best": -2, "amd": 2, "metis": 3, "nesdis": 4}
    if ordering is not None and ordering not in orderings:
        raise ValueError(f"ordering must be one of {sorted(orderings)}")
    if ordering is not None:
        _cpp.set_ordering(orderings[ordering])
        _cpp.clear_cache()
    if supernodal is not None:
        _cpp.set_supernodal(codes[supernodal])
        _cpp.clear_cache()
    if on_failure is not None:
        _cpp.set_nan_on_failure(on_failure == "nan")


def clear_cache():
    """Free all cached symbolic analyses and factorizations."""
    _cpp.clear_cache()


def cache_size():
    """Number of sparsity patterns currently cached."""
    return _cpp.cache_size()


def factorization_count():
    """Total numeric (re)factorizations performed since import.

    Bumped only on a real factorization, not on the value-cache skip. Useful
    for confirming that a fused :func:`factor_solve` / :func:`sample_gaussian`
    sweep factors ``A`` once rather than once per solve.
    """
    return _cpp.factorization_count()
