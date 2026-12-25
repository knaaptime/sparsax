"""The native calls, wrapped for JAX.

Everything the backends share: registering the native handlers, checking arguments,
``vmap`` rules that run a batch as one native call, and implicit differentiation of a
solve.  The public functions are in ``_cholmod``, ``_klu``, ``_umfpack`` and ``_ghk``.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import sparsax_cpp as _cpp

for _name, _handler in _cpp.ffi_handlers().items():
    jax.ffi.register_ffi_target(_name, _handler, platform="cpu")


def _require_x64():
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "sparsax requires 64-bit mode. Call "
            'jax.config.update("jax_enable_x64", True) before using it.'
        )


def _coo_args(Ai, Aj, Ax):
    """The COO triple every public function takes, converted and checked."""
    _require_x64()
    Ai = jnp.asarray(Ai, jnp.int32)
    Aj = jnp.asarray(Aj, jnp.int32)
    Ax = jnp.asarray(Ax, jnp.float64)
    if Ai.ndim != 1 or Ai.shape != Aj.shape or Ax.shape != Ai.shape:
        raise ValueError(
            f"Ai, Aj, Ax must be 1D with equal lengths, got "
            f"{Ai.shape}, {Aj.shape}, {Ax.shape}"
        )
    return Ai, Aj, Ax


def _rhs_arg(b):
    b = jnp.asarray(b, jnp.float64)
    if b.ndim not in (1, 2):
        raise ValueError(f"b must be 1D or 2D, got shape {b.shape}")
    return b


def _token_arg(token):
    _require_x64()
    token = jnp.asarray(token, jnp.int64)
    if token.shape != (2,):
        raise ValueError(f"token must be int64[2], got shape {token.shape}")
    return token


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
def _native(name, shape, dtype=jnp.float64):
    """The native call ``sparsax_{name}_f64``, whose result has this shape."""
    return jax.ffi.ffi_call(f"sparsax_{name}_f64", jax.ShapeDtypeStruct(shape, dtype))


# Each native operation comes as a pair, sparsax_X_f64 and sparsax_X_batched_f64.
# The builders below wrap a pair in custom_vmap, so that a vmap runs its loop in C++
# as one call, on several threads, instead of as XLA's per-element dispatch.  They
# serve all three backends, which differ only in the operation's name, and are cached
# because JAX recompiles for every new function object.
#
# `flag` is the operation's one static option: mode=... for a CHOLMOD solve,
# trans=... for an LU solve.


@functools.cache
def _batched_solve(name, **flag):
    """``f(Ai, Aj, Ax, b)`` with a batch axis on ``Ax`` and ``b``; nests under ``vmap``.

    Under another ``vmap`` the outer and existing axes are merged, the same batched
    handler solves the whole block, and the result is split again -- recursively, so
    any depth of nesting reduces to one native call.
    """
    attrs = {k: np.int64(v) for k, v in flag.items()}

    @jax.custom_batching.custom_vmap
    def call(Ai, Aj, Ax, b):
        return _native(f"{name}_batched", b.shape)(Ai, Aj, Ax, b, **attrs)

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

    return call


@functools.cache
def _solve_call(name, **flag):
    """``f(Ai, Aj, Ax, b)`` for a native solve.

    Under ``vmap`` over ``b`` alone it stays one call, with the batch as extra columns.
    """
    attrs = {k: np.int64(v) for k, v in flag.items()}

    @jax.custom_batching.custom_vmap
    def call(Ai, Aj, Ax, b):
        return _native(name, b.shape)(Ai, Aj, Ax, b, **attrs)

    @call.def_vmap
    def _call_vmap(axis_size, in_batched, Ai, Aj, Ax, b):
        Ai_batched, Aj_batched, Ax_batched, b_batched = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_batched, Aj_batched)
        if not Ax_batched and not b_batched:
            return call(Ai, Aj, Ax, b), False
        if not Ax_batched:
            return _solve_as_columns(lambda r: call(Ai, Aj, Ax, r), b), True
        if not b_batched:
            b = jnp.broadcast_to(b, (axis_size,) + b.shape)
        return _batched_solve(name, **flag)(Ai, Aj, Ax, b), True

    return _compiled(call)


@functools.cache
def _matrix_call(name, n, shape=(), dtype=jnp.float64):
    """``f(Ai, Aj, Ax)`` for a native call that takes a matrix and no right-hand side.

    ``shape`` is the shape of one result, or ``None`` for one value per COO entry.
    """

    def element_shape(Ai):
        return Ai.shape if shape is None else shape

    @jax.custom_batching.custom_vmap
    def batched(Ai, Aj, Ax):
        out = (Ax.shape[0],) + element_shape(Ai)
        return _native(f"{name}_batched", out, dtype)(Ai, Aj, Ax, n=np.int64(n))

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
        return _native(name, element_shape(Ai), dtype)(Ai, Aj, Ax, n=np.int64(n))

    @single.def_vmap
    def _single_vmap(axis_size, in_batched, Ai, Aj, Ax):
        Ai_batched, Aj_batched, Ax_batched = in_batched
        Ai, Aj = _share_pattern(Ai, Aj, Ai_batched, Aj_batched)
        if not Ax_batched:
            return single(Ai, Aj, Ax), False
        return batched(Ai, Aj, Ax), True

    return _compiled(single)


def _factor_call(name, n):
    """``f(Ai, Aj, Ax) -> token``; a ``vmap`` gives each element its own factor."""
    return _matrix_call(name, n, shape=(2,), dtype=jnp.int64)


@functools.cache
def _token_logdet_call(name):
    """``f(token) -> logdet``, whose ``vmap`` over tokens is one batched call."""

    @jax.custom_batching.custom_vmap
    def batched(token):
        return _native(f"{name}_batched", token.shape[:1])(token)

    @batched.def_vmap
    def _batched_vmap(axis_size, in_batched, token):
        outer, inner = token.shape[0], token.shape[1]
        out = batched(token.reshape((outer * inner, 2)))
        return out.reshape((outer, inner)), True

    @jax.custom_batching.custom_vmap
    def single(token):
        return _native(name, ())(token)

    @single.def_vmap
    def _single_vmap(axis_size, in_batched, token):
        return batched(token), True

    return _compiled(single)


@functools.cache
def _batched_token_solve(name, **flag):
    """A batched token solve (``(B, 2)``, ``(B, n[, k])``) that supports nested ``vmap``.

    The token counterpart of :func:`_batched_solve`: an outer batch of tokens merges
    into the existing batch axis, and an outer batch of ``b`` alone becomes extra
    columns for each token's factor.
    """
    attrs = {k: np.int64(v) for k, v in flag.items()}

    @jax.custom_batching.custom_vmap
    def call(token, b):
        return _native(f"{name}_batched", b.shape)(token, b, **attrs)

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

    return call


@functools.cache
def _token_solve_call(name, **flag):
    """``f(token, b)`` for a native solve with a held factor."""
    attrs = {k: np.int64(v) for k, v in flag.items()}

    @jax.custom_batching.custom_vmap
    def call(token, b):
        return _native(name, b.shape)(token, b, **attrs)

    @call.def_vmap
    def _call_vmap(axis_size, in_batched, token, b):
        token_batched, b_batched = in_batched
        if not token_batched:
            return _solve_as_columns(lambda r: call(token, r), b), True
        if not b_batched:
            b = jnp.broadcast_to(b, (axis_size,) + b.shape)
        return _batched_token_solve(name, **flag)(token, b), True

    return _compiled(call)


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


@functools.partial(_compiled, static_argnames="name")
def _solve_general(name, Ai, Aj, Ax, b):
    # AD by implicit differentiation (see _implicit_solve); the adjoint
    # system A^T v = g reuses the same cached factor (trans=1).  The gradient
    # is db = v, dAx[k] = -v_i x_j for COO entry k at (i, j).
    return _implicit_solve(
        Ai,
        Aj,
        Ax,
        b,
        solve=lambda Ax_, r: _solve_call(name, trans=0)(Ai, Aj, Ax_, r),
        transpose_solve=lambda Ax_, r: _solve_call(name, trans=1)(Ai, Aj, Ax_, r),
    )
