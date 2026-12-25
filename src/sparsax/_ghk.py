"""Choice probabilities by the GHK simulator, on a cached Cholesky factor."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from ._ffi import _coo_args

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
    Ai, Aj, Ax = _coo_args(Ai, Aj, Ax)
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
