"""Cache sizes, process-wide options and counters."""

import sparsax_cpp as _cpp


def _cache_size_code(n):
    # The native setters take a negative size to mean the default.
    return -1 if n is None else max(1, int(n))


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


def set_pattern_cache_size(n):
    """Set how many sparsity patterns each backend remembers (default 32).

    Each pattern keeps its symbolic analysis and its own cache of numeric factors,
    which hold nearly all of the memory.  When a backend meets one pattern too many it
    drops the least recently used, factors included.  Results do not change: a dropped
    pattern is analyzed again when it comes back, which costs about as much as a
    factorization, and tokens stay valid.  Raise ``n`` for a program that cycles
    through more patterns than this.

    Args:
        n: the most patterns to keep for each of CHOLMOD, KLU and UMFPACK, or ``None``
            for the default.
    """
    _cpp.set_pattern_cache_size(_cache_size_code(n))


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
