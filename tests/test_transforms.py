"""The solvers under compositions of jit, grad, vmap, scan and cond."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
import sparsax

N = 12


@pytest.fixture(scope="module")
def chain():
    """A tridiagonal SPD matrix by its upper triangle, and the dense log-determinant."""
    k = np.arange(N - 1)
    Ai = jnp.asarray(np.concatenate([np.arange(N), k]), jnp.int32)
    Aj = jnp.asarray(np.concatenate([np.arange(N), k + 1]), jnp.int32)
    Ax = jnp.asarray(np.concatenate([np.full(N, 4.0), -np.ones(N - 1)]))

    def dense(ax):
        upper = jnp.zeros((N, N)).at[Ai, Aj].add(ax)
        return upper + jnp.triu(upper, 1).T

    return Ai, Aj, Ax, dense


# Each wraps f(Ai, Aj, Ax) -> scalar and returns its gradient in Ax.  Except in the
# first two, the pattern reaches logdet as a tracer of a trace that ends before the
# backward pass runs, or that is not the innermost one.
GRADIENTS = {
    "grad": lambda f: jax.grad(f, argnums=2),
    "jit(grad)": lambda f: jax.jit(jax.grad(f, argnums=2)),
    "grad(jit)": lambda f: jax.grad(jax.jit(f), argnums=2),
    "grad(checkpoint)": lambda f: jax.grad(jax.checkpoint(f), argnums=2),
    "jit(grad(scan))": lambda f: jax.jit(
        jax.grad(
            lambda i, j, a: jax.lax.scan(
                lambda s, w: (s + w * f(i, j, a), None), 0.0, jnp.array([0.25, 0.75])
            )[0],
            argnums=2,
        )
    ),
    "jit(grad(cond))": lambda f: jax.jit(
        jax.grad(
            lambda i, j, a: jax.lax.cond(
                a[0] > 0, lambda v: f(i, j, v), lambda v: 0.0 * v.sum(), a
            ),
            argnums=2,
        )
    ),
}


class TestGradientCompositions:
    @pytest.mark.parametrize("how", GRADIENTS)
    def test_logdet(self, chain, how):
        Ai, Aj, Ax, dense = chain
        want = jax.grad(lambda a: jnp.linalg.slogdet(dense(a))[1])(Ax)
        got = GRADIENTS[how](lambda i, j, a: sparsax.logdet(i, j, a, N))(Ai, Aj, Ax)
        np.testing.assert_allclose(got, want, rtol=1e-12)

    @pytest.mark.parametrize("how", GRADIENTS)
    def test_solve(self, chain, how):
        Ai, Aj, Ax, dense = chain
        b = jnp.arange(1.0, N + 1)
        want = jax.grad(lambda a: jnp.linalg.solve(dense(a), b) @ b)(Ax)
        got = GRADIENTS[how](lambda i, j, a: sparsax.solve(i, j, a, b) @ b)(Ai, Aj, Ax)
        np.testing.assert_allclose(got, want, rtol=1e-11)

    def test_grad_of_jit_with_the_pattern_closed_over(self, chain):
        Ai, Aj, Ax, dense = chain
        want = jax.grad(lambda a: jnp.linalg.slogdet(dense(a))[1])(Ax)
        got = jax.grad(jax.jit(lambda a: sparsax.logdet(Ai, Aj, a, N)))(Ax)
        np.testing.assert_allclose(got, want, rtol=1e-12)


class TestCompiledOnce:
    """A call outside jit compiles once per shape; it used to retrace every time."""

    @pytest.mark.parametrize("solve", ["solve", "lu_solve", "umf_solve"])
    def test_a_second_solve_does_not_trace(self, chain, monkeypatch, solve):
        Ai, Aj, Ax, _ = chain
        b = jnp.ones(N)
        fn = getattr(sparsax, solve)
        fn(Ai, Aj, Ax, b).block_until_ready()

        def traced(*args, **kwargs):
            raise AssertionError("retraced")

        monkeypatch.setattr(sparsax._ffi, "_coo_matvec", traced)
        fn(Ai, Aj, 2.0 * Ax, b).block_until_ready()

    def test_the_caller_may_reuse_its_arrays(self):
        """The solve runs after the call returns, so it must not read numpy's memory."""
        n = 20_000
        k = np.arange(n - 1, dtype=np.int32)
        Ai = np.concatenate([np.arange(n, dtype=np.int32), k])
        Aj = np.concatenate([np.arange(n, dtype=np.int32), k + 1])
        Ax, b = np.empty(2 * n - 1), np.empty(n)
        for t in range(20):
            Ax[:n], Ax[n:], b[:] = 4.0 + 0.1 * t, -1.0, 1.0
            x = sparsax.solve(Ai, Aj, Ax, b)
            Ax[:n], b[:] = 50.0, 7.0
            x = np.asarray(x)
            residual = (4.0 + 0.1 * t) * x - 1.0
            residual[1:] -= x[:-1]
            residual[:-1] -= x[1:]
            np.testing.assert_allclose(residual, 0.0, atol=1e-12)


SOLVES = {
    "cholmod": sparsax.solve,
    "klu": sparsax.lu_solve,
    "umfpack": sparsax.umf_solve,
}


class TestBatchedPatterns:
    """A batch shares one pattern.  Copies of it are fine, different ones are not."""

    @pytest.fixture
    def patterns(self):
        Ai = np.array([0, 1, 2, 0], np.int32)
        Aj = np.array([[0, 1, 2, 1], [0, 1, 2, 2]], np.int32)
        return Ai, Aj, np.array([4.0, 5.0, 6.0, 1.0])

    @pytest.mark.parametrize("backend", SOLVES)
    def test_different_patterns_raise(self, patterns, backend):
        Ai, Aj, Ax = patterns
        f = jax.vmap(SOLVES[backend], in_axes=(None, 0, None, None))
        with pytest.raises(Exception, match="one sparsity pattern"):
            f(Ai, Aj, Ax, np.ones(3)).block_until_ready()

    def test_different_patterns_raise_without_a_right_hand_side(self, patterns):
        Ai, Aj, Ax = patterns
        f = jax.vmap(lambda j: sparsax.lu_logdet(Ai, j, Ax, 3))
        with pytest.raises(Exception, match="one sparsity pattern"):
            f(Aj).block_until_ready()

    def test_different_patterns_raise_under_nested_vmap(self, patterns):
        Ai, Aj, Ax = patterns
        f = jax.vmap(jax.vmap(sparsax.lu_solve, (None, 0, 0, None)), (None, 0, 0, None))
        same = np.stack([Aj[:1], Aj[:1]])
        axs = np.broadcast_to(Ax, (2, 1, 4))
        f(Ai, same, axs, np.ones(3)).block_until_ready()
        with pytest.raises(Exception, match="one sparsity pattern"):
            f(Ai, Aj[:, None], axs, np.ones(3)).block_until_ready()

    @pytest.mark.parametrize("backend", SOLVES)
    def test_copies_of_one_pattern_solve(self, patterns, backend):
        Ai, Aj, Ax = patterns
        solve = SOLVES[backend]
        b = np.array([1.0, 2.0, 3.0])
        copies = np.stack([Aj[0], Aj[0]])
        got = jax.vmap(solve, (None, 0, 0, None))(Ai, copies, np.stack([Ax, 2 * Ax]), b)
        np.testing.assert_allclose(got[0], solve(Ai, Aj[0], Ax, b), rtol=1e-14)
        np.testing.assert_allclose(got[1], solve(Ai, Aj[0], 2 * Ax, b), rtol=1e-14)

    def test_gradient_through_a_lifted_pattern(self, chain):
        """cond under vmap turns the pattern into a batch of copies."""
        Ai, Aj, Ax, _ = chain

        def f(scale):
            return jax.lax.cond(
                scale > 0,
                lambda s: sparsax.logdet(Ai, Aj, s * Ax, N),
                lambda s: 0.0 * s,
                scale,
            )

        got = jax.vmap(jax.grad(f))(jnp.array([1.0, 2.0]))
        np.testing.assert_allclose(got, [N / 1.0, N / 2.0], rtol=1e-12)


class TestNestedFactorSolve:
    def test_sample_gaussian(self, chain):
        Ai, Aj, Ax, _ = chain
        rng = np.random.default_rng(0)
        scale = jnp.asarray(rng.uniform(1.0, 2.0, (2, 3)))
        b, z = jnp.asarray(rng.normal(size=(2, 2, 3, N)))

        def draw(s, b, z):
            return sparsax.sample_gaussian(Ai, Aj, s * Ax, b, z, want_logdet=True)

        eta, mean, ld = jax.vmap(jax.vmap(draw))(scale, b, z)
        for i in range(2):
            for j in range(3):
                e, m, d = draw(scale[i, j], b[i, j], z[i, j])
                np.testing.assert_allclose(eta[i, j], e, rtol=1e-12)
                np.testing.assert_allclose(mean[i, j], m, rtol=1e-12)
                np.testing.assert_allclose(ld[i, j], d, rtol=1e-12)

    def test_the_outer_batch_over_one_argument(self, chain):
        """Chains outside, posterior draws inside: only z varies in the inner vmap."""
        Ai, Aj, Ax, _ = chain
        z = jnp.asarray(np.random.default_rng(1).normal(size=(4, N)))
        b = jnp.ones(N)
        scale = jnp.array([1.0, 3.0])

        def draw(s, z):
            return sparsax.sample_gaussian(Ai, Aj, s * Ax, b, z)[0]

        inner = jax.vmap(draw, (None, 0))
        got = jax.vmap(inner, (0, None))(scale, z)
        for i, s in enumerate(scale):
            np.testing.assert_allclose(got[i], inner(s, z), rtol=1e-12)

    def test_nesting_stays_one_native_call(self, chain):
        Ai, Aj, Ax, _ = chain
        scale = jnp.ones((2, 3))
        f = jax.vmap(
            jax.vmap(lambda s: sparsax.sample_gaussian(Ai, Aj, s * Ax, Ax[:N], Ax[:N]))
        )
        assert str(jax.make_jaxpr(f)(scale)).count("sparsax_factor_solve") == 1
