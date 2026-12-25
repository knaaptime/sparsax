"""The bound on cached sparsity patterns, and the check on a matrix's triangle.

Each backend keeps its most recently used patterns.  Dropping one must change no
result, invalidate no token, and free the factors that pattern held.
"""

import threading

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import sparsax

SOLVES = {
    "cholmod": sparsax.solve,
    "klu": sparsax.lu_solve,
    "umfpack": sparsax.umf_solve,
}
N = 40


@pytest.fixture(autouse=True)
def _fresh_cache():
    sparsax.clear_cache()
    yield
    sparsax.set_pattern_cache_size(None)
    sparsax.clear_cache()


def matrix(k):
    """An SPD matrix whose pattern differs for each k in [2, N)."""
    A = sp.lil_matrix(sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(N, N)))
    A[0, k] = A[k, 0] = -0.5
    A = A.tocoo()
    return A.row.astype(np.int32), A.col.astype(np.int32), A.data, A.toarray()


def factorizations(solve, k, scale=1.0):
    Ai, Aj, Ax, dense = matrix(k)
    b = np.arange(1.0, N + 1)
    before = sparsax.factorization_count()
    x = np.asarray(solve(Ai, Aj, Ax * scale, b))
    np.testing.assert_allclose(x, np.linalg.solve(dense * scale, b), rtol=1e-12)
    return sparsax.factorization_count() - before


@pytest.mark.parametrize("solve", SOLVES.values(), ids=SOLVES)
class TestPatternLimit:
    def test_default_is_32(self, solve):
        for k in range(2, 37):
            factorizations(solve, k)
        assert sparsax.cache_size() == 32

    def test_least_recently_used_goes_first(self, solve):
        sparsax.set_pattern_cache_size(3)
        for k in (2, 3, 4):
            factorizations(solve, k)
        assert factorizations(solve, 2) == 0  # now the most recent
        factorizations(solve, 5)  # drops 3
        assert sparsax.cache_size() == 3
        assert [factorizations(solve, k) for k in (2, 4, 5)] == [0, 0, 0]
        assert factorizations(solve, 3) == 1

    def test_repeated_use_counts_as_use(self, solve):
        # Calls that find the pattern the thread used last skip the registry.
        sparsax.set_pattern_cache_size(2)
        factorizations(solve, 2)
        factorizations(solve, 3)
        for _ in range(3):
            factorizations(solve, 2)
        factorizations(solve, 4)  # drops 3
        assert factorizations(solve, 2) == 0

    def test_lowering_the_limit_drops_at_once(self, solve):
        for k in range(2, 10):
            factorizations(solve, k)
        sparsax.set_pattern_cache_size(1)
        assert sparsax.cache_size() == 1
        assert factorizations(solve, 9) == 0

    def test_none_restores_the_default(self, solve):
        sparsax.set_pattern_cache_size(1)
        sparsax.set_pattern_cache_size(None)
        for k in range(2, 10):
            factorizations(solve, k)
        assert sparsax.cache_size() == 8

    def test_the_limit_is_at_least_one(self, solve):
        sparsax.set_pattern_cache_size(0)
        factorizations(solve, 2)
        assert sparsax.cache_size() == 1
        assert factorizations(solve, 2) == 0

    def test_threads_evicting_each_others_patterns(self, solve):
        sparsax.set_pattern_cache_size(2)
        errors = []

        def work(seed):
            order = np.random.default_rng(seed).integers(2, 7, size=40)
            try:
                for step, k in enumerate(order):
                    factorizations(solve, int(k), 1.0 + 0.1 * (step % 3))
            except Exception as error:  # reported by the main thread
                errors.append(error)

        threads = [threading.Thread(target=work, args=(s,)) for s in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors[0]
        assert sparsax.cache_size() <= 2


def test_the_limit_is_per_backend():
    sparsax.set_pattern_cache_size(2)
    for solve in SOLVES.values():
        for k in range(2, 6):
            factorizations(solve, k)
    assert sparsax.cache_size() == 6


@pytest.mark.parametrize("prefix", ["", "lu_", "umf_"])
def test_a_token_outlives_its_pattern(prefix):
    sparsax.set_pattern_cache_size(1)
    Ai, Aj, Ax, dense = matrix(2)
    b = np.arange(1.0, N + 1)
    token = getattr(sparsax, prefix + "factor")(Ai, Aj, Ax, n=N)
    for k in (3, 4):
        factorizations(getattr(sparsax, prefix + "solve"), k)
    x = getattr(sparsax, prefix + "solve_factor")(token, b)
    np.testing.assert_allclose(x, np.linalg.solve(dense, b), rtol=1e-12)
    ld = getattr(sparsax, prefix + "logdet_factor")(token)
    np.testing.assert_allclose(ld, np.linalg.slogdet(dense)[1], rtol=1e-12)


READS_UPPER = {
    "solve": lambda Ai, Aj, Ax: sparsax.solve(Ai, Aj, Ax, np.ones(N)),
    "logdet": lambda Ai, Aj, Ax: sparsax.logdet(Ai, Aj, Ax, n=N),
    "selinv": lambda Ai, Aj, Ax: sparsax.selinv(Ai, Aj, Ax, n=N),
    "factor": lambda Ai, Aj, Ax: sparsax.factor(Ai, Aj, Ax, n=N),
    "vmap(solve)": lambda Ai, Aj, Ax: jax.vmap(
        lambda v: sparsax.solve(Ai, Aj, v, np.ones(N))
    )(np.stack([Ax, 2 * Ax])),
}


class TestTriangle:
    """CHOLMOD's functions skip entries below the diagonal."""

    @pytest.mark.parametrize("f", READS_UPPER.values(), ids=READS_UPPER)
    @pytest.mark.parametrize("on_failure", ["raise", "nan"])
    def test_a_lower_triangle_alone_is_an_error(self, f, on_failure):
        Ai, Aj, Ax, _ = matrix(5)
        low = Ai >= Aj
        sparsax.set_options(on_failure=on_failure)
        try:
            with pytest.raises(Exception, match="swap Ai and Aj"):
                jax.block_until_ready(f(Ai[low], Aj[low], Ax[low]))
        finally:
            sparsax.set_options(on_failure="raise")

    def test_the_fix_the_message_names_works(self):
        Ai, Aj, Ax, dense = matrix(5)
        low = Ai >= Aj
        x = sparsax.solve(Aj[low], Ai[low], Ax[low], np.ones(N))
        np.testing.assert_allclose(x, np.linalg.solve(dense, np.ones(N)), rtol=1e-12)

    def test_full_upper_and_diagonal_input_still_work(self):
        Ai, Aj, Ax, dense = matrix(5)
        for keep, A in (
            (np.ones(len(Ai), bool), dense),
            (Ai <= Aj, dense),
            (Ai == Aj, np.diag(np.diag(dense))),
        ):
            x = sparsax.solve(Ai[keep], Aj[keep], Ax[keep], np.ones(N))
            np.testing.assert_allclose(x, np.linalg.solve(A, np.ones(N)), rtol=1e-12)

    def test_lu_takes_a_lower_triangle(self):
        Ai, Aj, Ax, dense = matrix(5)
        low = Ai >= Aj
        for solve in (sparsax.lu_solve, sparsax.umf_solve):
            x = solve(Ai[low], Aj[low], Ax[low], np.ones(N))
            np.testing.assert_allclose(
                x, np.linalg.solve(np.tril(dense), np.ones(N)), rtol=1e-12
            )


def test_every_function_checks_coo_lengths():
    Ai, Aj, Ax, _ = matrix(5)
    for name in ("logdet", "selinv", "rcond", "factor", "lu_logdet", "umf_logdet"):
        with pytest.raises(ValueError, match="equal lengths"):
            getattr(sparsax, name)(Ai, Aj[:-1], Ax, n=N)


def test_lu_logdet_gradient_through_the_normal_matrix():
    """The recipe in the README's "The gradient of an LU log-determinant"."""
    n = 60
    rng = np.random.default_rng(3)
    W = sp.random(n, n, density=0.08, random_state=rng, format="lil")
    W.setdiag(0)
    W = sp.csr_matrix(W / np.maximum(W.sum(axis=1), 1e-12))
    A = sp.coo_matrix(sp.identity(n) - 0.7 * W)
    # A duplicate, which sparsax sums.
    Ai = np.append(A.row, A.row[0]).astype(np.int32)
    Aj = np.append(A.col, A.col[0]).astype(np.int32)
    Ax = np.append(A.data, 0.25 * A.data[0])
    dense = np.zeros((n, n))
    np.add.at(dense, (Ai, Aj), Ax)

    nnz = len(Ai)
    rows = sp.csr_matrix((np.ones(nnz), (Ai, np.arange(nnz))))
    p, q = (rows.T @ rows).nonzero()
    keep = Aj[p] <= Aj[q]
    p, q = p[keep], q[keep]

    def lu_logdet_with_gradient(Ax):
        return 0.5 * sparsax.logdet(Aj[p], Aj[q], Ax[p] * Ax[q], n=n)

    value, grad = jax.jit(jax.value_and_grad(lu_logdet_with_gradient))(jnp.asarray(Ax))
    np.testing.assert_allclose(value, sparsax.lu_logdet(Ai, Aj, Ax, n=n), atol=1e-11)
    np.testing.assert_allclose(grad, np.linalg.inv(dense).T[Ai, Aj], atol=1e-11)
