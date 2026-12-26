"""CHOLMOD: sparse Cholesky for a symmetric positive definite ``A``."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from ._ffi import (
    _compiled,
    _coo_args,
    _factor_call,
    _implicit_solve,
    _matrix_call,
    _rhs_arg,
    _share_pattern,
    _solve_call,
    _token_arg,
    _token_logdet_call,
    _token_solve_call,
)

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
        solve=lambda Ax_, r: _solve_call("solve", mode=MODE_A)(Ai, Aj, Ax_, r),
        upper=True,
    )


def solve(Ai, Aj, Ax, b, mode=MODE_A):
    """Solve ``A x = b`` for symmetric positive definite sparse ``A``.

    Works inside ``@jax.jit``; the sparsity pattern's symbolic analysis is
    computed once and cached across calls.

    Args:
        Ai: ``[n_nz]`` int32 — COO row indices.
        Aj: ``[n_nz]`` int32 — COO column indices. The matrix is taken from the
            upper triangle: entries with ``Ai > Aj`` are ignored, and a lower
            triangle on its own is an error.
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
    Ai, Aj, Ax = _coo_args(Ai, Aj, Ax)
    b = _rhs_arg(b)
    if mode != MODE_A:
        # Factor-part solves are building blocks (e.g. MVN sampling); AD
        # through them is not defined.
        return _solve_call("solve", mode=mode)(Ai, Aj, Ax, b)
    return _solve_spd(Ai, Aj, Ax, b)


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
    return _matrix_call("logdet", n)(Ai, Aj, Ax)


def _logdet_fwd(Ai, Aj, Ax, n):
    return _matrix_call("logdet", n)(Ai, Aj, Ax), (Ai, Aj, Ax)


def _logdet_bwd(n, saved, g):
    Ai, Aj, Ax = saved
    z = _matrix_call("selinv", n, shape=None)(Ai, Aj, Ax)
    return None, None, g * jnp.where(Ai == Aj, z, jnp.where(Ai < Aj, 2.0 * z, 0.0))


_logdet_vjp.defvjp(_logdet_fwd, _logdet_bwd)


_logdet_spd = _compiled(_logdet_vjp, static_argnames="n")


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
    return _logdet_spd(*_coo_args(Ai, Aj, Ax), int(n))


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
    return _matrix_call("selinv", int(n), shape=None)(*_coo_args(Ai, Aj, Ax))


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
    return _matrix_call("rcond", int(n))(*_coo_args(Ai, Aj, Ax))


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
        # An outer vmap merges into the batch axis, as in _batched_solve.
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
    Ai, Aj, Ax = _coo_args(Ai, Aj, Ax)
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
    return _factor_call("factor", int(n))(*_coo_args(Ai, Aj, Ax))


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
    return _token_solve_call("solve_factor", mode=mode)(_token_arg(token), _rhs_arg(b))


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
    return _token_logdet_call("logdet_factor")(_token_arg(token))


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
    Ai, Aj, Ax = _coo_args(Ai, Aj, Ax)
    b = _rhs_arg(b)
    C = jnp.asarray(C, jnp.float64)
    if C.ndim == 1:
        C = C[:, None]
    if C.ndim != 2:
        raise ValueError(f"C must be 1D or 2D (n, k), got shape {C.shape}")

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
