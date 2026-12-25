"""UMFPACK: the second sparse-LU backend for a non-symmetric ``A``.

Same shape as the KLU functions in ``_klu`` — COO in, pattern-keyed symbolic cache,
a cache of numeric factors, one native call per vmap batch — but backed by
SuiteSparse UMFPACK instead of KLU. Which of the two is faster depends on how
dense the graph is, and the difference is large in both directions:

  - KLU has a third stage UMFPACK lacks (klu_analyze -> klu_factor ->
    klu_refactor), whose refactor reuses the symbolic analysis *and the pivot
    ordering*, so a refactor at a new rho is pure numeric work. That saves
    74-86% of a full factorization while the graph is sparse.
  - UMFPACK re-pivots inside every numeric() call (it is multifrontal with
    partial pivoting, so the pivot sequence depends on the values), but it is
    frontal and uses BLAS3, where KLU is a scalar circuit-simulation code with
    no supernodal path. Once fronts get wide, that wins by a lot.

Measured on distance-band graphs at n = 3,000, KLU wins ~4-5x at mean degree
<= 8 and loses 3.5-8.6x above ~25. But the crossover moves with n — mean
degree ~30 at n = 1,500 falling to ~15 at n = 12,000 — so a hardcoded degree
threshold is wrong at both ends. lu_backend routes on KLU's flops per factor
entry instead, which depends on the pattern alone.

umf_logdet reads log|det(A)| straight out of umfpack_*_get_determinant, which
returns the determinant in mantissa/exponent form (det = Mx * 10^Ex). KLU
exposes no equivalent, so lu_logdet reconstructs the same number as a sum of n
logarithms off the U diagonal and the row scale factors — overflow-safe too,
but carrying rounding accumulated over n terms.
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
    return _solve_general("umf_solve", *_coo_args(Ai, Aj, Ax), _rhs_arg(b))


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

    Not differentiable, for the reason :func:`lu_logdet` gives, and with the same
    way round it.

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
    return _matrix_call("umf_logdet", int(n))(*_coo_args(Ai, Aj, Ax))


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
    out = _matrix_call("umf_slogdet", int(n), shape=(2,))(*_coo_args(Ai, Aj, Ax))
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
    return _matrix_call("umf_rcond", int(n))(*_coo_args(Ai, Aj, Ax))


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
    return _factor_call("umf_factor", int(n))(*_coo_args(Ai, Aj, Ax))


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
    return _token_solve_call("umf_solve_factor", trans=int(bool(trans)))(
        _token_arg(token), _rhs_arg(b)
    )


def umf_logdet_factor(token):
    """Return ``log|det(A)|`` from a pre-computed UMFPACK factor (no refactor).

    Reads the determinant off the factor held in ``token`` (from
    :func:`umf_factor`) with ``umfpack_*_get_determinant``. Not differentiable.

    Args:
        token: token from :func:`umf_factor`.

    Returns:
        Scalar float64 ``log(abs(det(A)))``.
    """
    return _token_logdet_call("umf_logdet_factor")(_token_arg(token))
