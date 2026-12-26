"""KLU: sparse LU for a non-symmetric ``A`` (e.g. ``A = I - rho W``).

The spatial-econometrics counterpart to CHOLMOD's :func:`solve`: when W is
row-standardised (or otherwise asymmetric and not d-symmetrisable), A is
non-symmetric and CHOLMOD does not apply, so these route to SuiteSparse KLU
instead. Same JIT/vmap story — the pattern's symbolic analysis is cached and
a whole vmap batch is solved in one native call — but backed by an LU factor
cache (see set_lu_cache_size) so a factor-once-solve-many sweep (a shift-invert
Krylov basis at a fixed rho, say) reuses the factor across chains under vmap.
"""

from ._ffi import (
    _coo_args,
    _factor_call,
    _matrix_call,
    _rhs_arg,
    _solve_general,
    _token_arg,
    _token_logdet_call,
    _token_solve_call,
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
    return _solve_general("lu_solve", *_coo_args(Ai, Aj, Ax), _rhs_arg(b))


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


def lu_logdet(Ai, Aj, Ax, n):
    """Log-determinant of a general (non-symmetric) sparse matrix via KLU.

    The non-symmetric counterpart of :func:`logdet`: computes
    ``log|det(A)|`` from the KLU factor's ``U`` diagonal (plus the row-scale
    correction), an ``O(n)`` C-side sum. Use it when ``A`` is not symmetric
    positive definite — e.g. ``A = I - rho W`` for a row-standardised spatial
    weights matrix ``W``. Works inside ``@jax.jit`` / ``lax.scan``; shares the
    per-pattern factor cache with :func:`lu_solve`, so a ``lu_solve`` and a
    ``lu_logdet`` with identical values factorize only once.

    Not differentiable: the gradient is a selected inverse, which KLU does not
    expose. When you need it, ``0.5 * logdet`` of ``A'A`` is the same number and is
    differentiable; the README's "The gradient of an LU log-determinant" has the code.
    For symmetric positive definite ``A`` use :func:`logdet` itself.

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
    return _matrix_call("lu_logdet", int(n))(*_coo_args(Ai, Aj, Ax))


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
    out = _matrix_call("lu_slogdet", int(n), shape=(2,))(*_coo_args(Ai, Aj, Ax))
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
    return _matrix_call("lu_rcond", int(n))(*_coo_args(Ai, Aj, Ax))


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
    return _factor_call("lu_factor", int(n))(*_coo_args(Ai, Aj, Ax))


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
    return _token_solve_call("lu_solve_factor", trans=int(bool(trans)))(
        _token_arg(token), _rhs_arg(b)
    )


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
    return _token_logdet_call("lu_logdet_factor")(_token_arg(token))
