"""Numeric factors evicted from a full cache are refactored in place.

Once a pattern's value cache is full, a factorization at new values reuses the
storage of the factor it evicts -- CHOLMOD refactors it, KLU runs klu_refactor
on its pivot sequence -- provided nothing else holds that factor.  These tests
shrink the caches so every call recycles, and pin the results to dense algebra.
"""

import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp
import sparsax


def _rook_W(side):
    path = sp.diags([np.ones(side - 1), np.ones(side - 1)], [-1, 1])
    eye = sp.identity(side)
    W = (sp.kron(eye, path) + sp.kron(path, eye)).tocsr()
    return (sp.diags(1.0 / np.asarray(W.sum(axis=1)).ravel()) @ W).tocoo()


@pytest.fixture
def tiny_caches():
    sparsax.set_lu_cache_size(2)
    sparsax.set_umf_cache_size(2)
    sparsax.set_num_cache_size(2)
    yield
    sparsax.set_lu_cache_size(None)
    sparsax.set_umf_cache_size(None)
    sparsax.set_num_cache_size(None)
    sparsax.clear_cache()


def _lu_system():
    W = _rook_W(8)
    n = W.shape[0]
    Ai = np.concatenate([np.arange(n), W.row]).astype(np.int32)
    Aj = np.concatenate([np.arange(n), W.col]).astype(np.int32)
    return Ai, Aj, lambda rho: np.concatenate([np.ones(n), -rho * W.data]), W, n


@pytest.mark.parametrize("backend", ["klu", "umfpack"])
def test_lu_refactors_stay_exact(tiny_caches, backend):
    solve = {"klu": sparsax.lu_solve, "umfpack": sparsax.umf_solve}[backend]
    Ai, Aj, values, W, n = _lu_system()
    b = np.random.default_rng(0).standard_normal((n, 3))
    f = jax.jit(lambda ax, b: solve(Ai, Aj, ax, b))
    for rho in np.linspace(-0.9, 0.9, 13):  # every call past the second recycles
        A = np.eye(n) - rho * W.toarray()
        x = np.asarray(f(jnp.asarray(values(rho)), jnp.asarray(b)))
        np.testing.assert_allclose(x, np.linalg.solve(A, b), rtol=1e-12, atol=1e-12)
        # Transposed solve (the VJP) from the same recycled factor.
        _, vjp = jax.vjp(
            lambda bb: solve(Ai, Aj, jnp.asarray(values(rho)), bb), jnp.asarray(b)
        )
        g = np.asarray(vjp(jnp.asarray(b))[0])
        np.testing.assert_allclose(g, np.linalg.solve(A.T, b), rtol=1e-12, atol=1e-12)


def test_cholmod_refactors_stay_exact(tiny_caches):
    W = _rook_W(8)
    S = ((W + W.T) / 2).tocoo()
    n = S.shape[0]
    up = S.row <= S.col
    Ai = np.concatenate([np.arange(n), S.row[up]]).astype(np.int32)
    Aj = np.concatenate([np.arange(n), S.col[up]]).astype(np.int32)
    b = np.random.default_rng(1).standard_normal(n)
    for mode in ("simplicial", "supernodal"):
        sparsax.set_options(supernodal=mode)
        sparsax.set_num_cache_size(2)
        for rho in np.linspace(-0.9, 0.9, 11):
            ax = jnp.asarray(np.concatenate([np.ones(n), -rho * S.data[up]]))
            A = np.eye(n) - rho * S.toarray()
            x = np.asarray(sparsax.solve(Ai, Aj, ax, jnp.asarray(b)))
            np.testing.assert_allclose(x, np.linalg.solve(A, b), rtol=1e-12, atol=1e-12)
            ld = float(sparsax.logdet(Ai, Aj, ax, n))
            np.testing.assert_allclose(ld, np.linalg.slogdet(A)[1], rtol=1e-12)
    sparsax.set_options(supernodal="auto")


def test_held_klu_factor_is_not_recycled(tiny_caches):
    """A token keeps its factor even after the cache has cycled past it."""
    Ai, Aj, values, W, n = _lu_system()
    b = jnp.asarray(np.random.default_rng(2).standard_normal(n))
    tok = sparsax.lu_factor(Ai, Aj, jnp.asarray(values(0.4)), n)
    for rho in np.linspace(-0.8, 0.8, 9):  # evict and recycle repeatedly
        sparsax.lu_solve(Ai, Aj, jnp.asarray(values(rho)), b).block_until_ready()
    x = np.asarray(sparsax.lu_solve_factor(tok, b))
    A = np.eye(n) - 0.4 * W.toarray()
    np.testing.assert_allclose(x, np.linalg.solve(A, np.asarray(b)), rtol=1e-12)


def test_klu_unstable_refactor_falls_back_to_pivoting(tiny_caches):
    """Reusing diagonal pivots on a zero-diagonal matrix fails; KLU re-pivots."""
    Ai = np.array([0, 0, 1, 1], dtype=np.int32)
    Aj = np.array([0, 1, 0, 1], dtype=np.int32)
    b = jnp.asarray([1.0, 2.0])
    diag_dominant = jnp.asarray([2.0, 1.0, 1.0, 2.0])
    sparsax.lu_solve(Ai, Aj, diag_dominant, b).block_until_ready()
    sparsax.lu_solve(Ai, Aj, diag_dominant * 1.5, b).block_until_ready()  # fills cache
    swap = jnp.asarray([0.0, 1.0, 1.0, 0.0])  # nonsingular, zero diagonal
    x = np.asarray(sparsax.lu_solve(Ai, Aj, swap, b))
    np.testing.assert_allclose(x, [2.0, 1.0], atol=1e-14)


@pytest.mark.parametrize("backend", ["cholmod", "klu", "umfpack"])
def test_token_tables_are_bounded(backend):
    """Only the newest tokens pin factors; an older one fails as stale."""
    if backend == "cholmod":
        W = _rook_W(6)
        S = ((W + W.T) / 2).tocoo()
        n = S.shape[0]
        up = S.row <= S.col
        Ai = np.concatenate([np.arange(n), S.row[up]]).astype(np.int32)
        Aj = np.concatenate([np.arange(n), S.col[up]]).astype(np.int32)
        values = lambda rho: np.concatenate([np.ones(n), -rho * S.data[up]])  # noqa: E731
        factor, solve_factor = sparsax.factor, sparsax.solve_factor
    else:
        Ai, Aj, values, _, n = _lu_system()
        factor, solve_factor = {
            "klu": (sparsax.lu_factor, sparsax.lu_solve_factor),
            "umfpack": (sparsax.umf_factor, sparsax.umf_solve_factor),
        }[backend]
    b = jnp.ones(n)
    sparsax.set_token_cache_size(3)
    try:
        tokens = [
            factor(Ai, Aj, jnp.asarray(values(r)), n) for r in (0.1, 0.2, 0.3, 0.4, 0.5)
        ]
        for tok in tokens[-3:]:  # the newest three still solve
            assert np.all(np.isfinite(np.asarray(solve_factor(tok, b))))
        with pytest.raises(Exception, match="stale factor token"):
            np.asarray(solve_factor(tokens[0], b))
    finally:
        sparsax.set_token_cache_size(64)
        sparsax.clear_cache()


@pytest.mark.parametrize("batch", [32, 100])
def test_default_cholmod_cache_gives_each_chain_one_factorization(batch):
    """A vmapped value_and_grad must not evict a chain's factor mid-evaluation.

    One evaluation calls the factor several times (solve, logdet, the two
    gradients).  If the batch outgrows the cache those calls miss and refactor.
    In a subprocess because another test may have changed the cache size, and the
    default is the point.
    """
    script = textwrap.dedent(
        """
        import sys

        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import numpy as np
        import sparsax

        n = 40
        Ai = np.concatenate([np.arange(n), np.arange(n - 1)]).astype(np.int32)
        Aj = np.concatenate([np.arange(n), np.arange(1, n)]).astype(np.int32)
        Ax = np.concatenate([np.full(n, 3.0), np.full(n - 1, -1.0)])
        b = jnp.ones(n)

        def logp(scale):
            ax = scale * Ax
            x = sparsax.solve(Ai, Aj, ax, b)
            return -0.5 * b @ x + 0.5 * sparsax.logdet(Ai, Aj, ax, n)

        batch = int(sys.argv[1])
        f = jax.jit(jax.vmap(jax.value_and_grad(logp)))
        scales = 1.0 + 0.01 * jnp.arange(batch)
        jax.block_until_ready(f(scales))
        before = sparsax.factorization_count()
        jax.block_until_ready(f(3.0 * scales))  # no value in common with the first
        print(sparsax.factorization_count() - before)
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(batch)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert int(proc.stdout.strip()) == batch


@pytest.mark.parametrize(
    "solve, set_size",
    [
        (sparsax.solve, sparsax.set_num_cache_size),
        (sparsax.lu_solve, sparsax.set_lu_cache_size),
        (sparsax.umf_solve, sparsax.set_umf_cache_size),
    ],
    ids=["cholmod", "klu", "umfpack"],
)
def test_shrinking_a_cache_releases_what_no_longer_fits(solve, set_size):
    """A cap is a bound on memory, so lowering it must take effect at once."""
    A = 3.0 * np.eye(12) - np.eye(12, k=1) - np.eye(12, k=-1)
    Ai, Aj = np.nonzero(A)
    Ai, Aj = Ai.astype(np.int32), Aj.astype(np.int32)
    Ax = A[Ai, Aj]
    b = np.ones(12)
    scales = [1.0, 2.0, 3.0, 4.0]
    try:
        set_size(4)
        sparsax.clear_cache()
        for s in scales:
            jax.block_until_ready(solve(Ai, Aj, s * Ax, b))
        before = sparsax.factorization_count()
        for s in scales:
            jax.block_until_ready(solve(Ai, Aj, s * Ax, b))
        assert sparsax.factorization_count() == before  # all four were held

        set_size(1)
        for s in scales:
            jax.block_until_ready(solve(Ai, Aj, s * Ax, b))
        assert sparsax.factorization_count() >= before + 3  # at most one still was
        x = solve(Ai, Aj, 2.0 * Ax, b)
        np.testing.assert_allclose(x, np.linalg.solve(2.0 * A, b))
    finally:
        set_size(None)
        sparsax.clear_cache()


BACKENDS = {
    "cholmod": (
        sparsax.solve,
        sparsax.factor,
        sparsax.solve_factor,
        sparsax.set_num_cache_size,
    ),
    "klu": (
        sparsax.lu_solve,
        sparsax.lu_factor,
        sparsax.lu_solve_factor,
        sparsax.set_lu_cache_size,
    ),
    "umfpack": (
        sparsax.umf_solve,
        sparsax.umf_factor,
        sparsax.umf_solve_factor,
        sparsax.set_umf_cache_size,
    ),
}


@pytest.fixture(params=BACKENDS)
def backend(request):
    yield BACKENDS[request.param]
    BACKENDS[request.param][-1](None)
    sparsax.set_token_cache_size(64)
    sparsax.clear_cache()


@pytest.fixture
def tridiagonal():
    A = 3.0 * np.eye(12) - np.eye(12, k=1) - np.eye(12, k=-1)
    Ai, Aj = np.nonzero(A)
    return Ai.astype(np.int32), Aj.astype(np.int32), jnp.asarray(A[Ai, Aj]), A


class TestBatchLargerThanTheLimits:
    """100 elements against defaults of 64 tokens and 32 cached factors."""

    scales = jnp.linspace(1.0, 2.0, 100)

    def test_every_token_is_usable(self, backend, tridiagonal):
        _, factor, solve_factor, _ = backend
        Ai, Aj, Ax, A = tridiagonal
        tokens = jax.vmap(lambda s: factor(Ai, Aj, s * Ax, 12))(self.scales)
        b = jnp.ones(12)
        x = jax.vmap(solve_factor, (0, None))(tokens, b)
        want = np.linalg.solve(A, b) / np.asarray(self.scales)[:, None]
        np.testing.assert_allclose(x, want, rtol=1e-12)

    def test_a_batch_expires_together(self, backend, tridiagonal):
        """cap - 1 newer tokens leave all of an earlier batch; one more ends it."""
        _, factor, solve_factor, _ = backend
        Ai, Aj, Ax, _ = tridiagonal
        b = jnp.ones(12)
        sparsax.set_token_cache_size(3)
        tokens = jax.vmap(lambda s: factor(Ai, Aj, s * Ax, 12))(self.scales)
        factor(Ai, Aj, 3.0 * Ax, 12)
        factor(Ai, Aj, 4.0 * Ax, 12)
        for tok in (tokens[0], tokens[-1]):
            solve_factor(tok, b).block_until_ready()
        factor(Ai, Aj, 5.0 * Ax, 12).block_until_ready()
        for tok in (tokens[0], tokens[-1]):
            with pytest.raises(Exception, match="stale factor token"):
                solve_factor(tok, b).block_until_ready()

    def refactorizations(self, solve, Ai, Aj, Ax):
        f = jax.vmap(lambda s: solve(Ai, Aj, s * Ax, jnp.ones(12)))
        jax.block_until_ready(f(self.scales))
        before = sparsax.factorization_count()
        jax.block_until_ready(f(self.scales))
        return sparsax.factorization_count() - before

    def test_the_default_cache_holds_the_batch(self, backend, tridiagonal):
        solve, _, _, set_size = backend
        set_size(None)
        assert self.refactorizations(solve, *tridiagonal[:3]) == 0

    def test_a_size_set_by_the_user_is_a_bound(self, backend, tridiagonal):
        solve, _, _, set_size = backend
        set_size(32)
        assert self.refactorizations(solve, *tridiagonal[:3]) >= 100 - 32

    def test_none_restores_the_default(self, backend, tridiagonal):
        solve, _, _, set_size = backend
        set_size(4)
        set_size(None)
        assert self.refactorizations(solve, *tridiagonal[:3]) == 0

    def test_threads_growing_one_cache_and_expiring_tokens(self, backend, tridiagonal):
        """A token either solves its own system or says it is stale."""
        solve, factor, solve_factor, set_size = backend
        Ai, Aj, Ax, A = tridiagonal
        b = jnp.ones(12)
        x1 = np.linalg.solve(A, b)
        set_size(None)
        sparsax.set_token_cache_size(20)
        make = jax.jit(jax.vmap(lambda s: factor(Ai, Aj, s * Ax, 12)))
        use = jax.jit(jax.vmap(solve_factor, (0, None)))
        direct = jax.jit(jax.vmap(lambda s: solve(Ai, Aj, s * Ax, b)))

        def chain(seed):
            rng = np.random.default_rng(seed)
            solved = 0
            for _ in range(15):
                scales = rng.uniform(1.0, 2.0, 40)
                want = x1 / scales[:, None]
                np.testing.assert_allclose(direct(scales), want, rtol=1e-12)
                try:
                    x = np.asarray(use(make(scales), b))
                except Exception as error:
                    assert "stale factor token" in str(error)
                    continue
                np.testing.assert_allclose(x, want, rtol=1e-12)
                solved += 1
            return solved

        with ThreadPoolExecutor(6) as pool:
            assert sum(pool.map(chain, range(6))) > 0
