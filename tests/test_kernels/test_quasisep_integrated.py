import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinygp import GaussianProcess
from tinygp.kernels import quasisep
from tinygp.solvers import DirectSolver, QuasisepSolver
from tinygp.test_utils import assert_allclose

# Kernels with smooth covariance functions for checking the integrals against
# Gauss-Legendre quadrature
SMOOTH_KERNELS = [
    quasisep.SHO(omega=1.5, quality=3.5, sigma=1.3),
    quasisep.SHO(omega=1.5, quality=0.5, sigma=1.3),
    quasisep.SHO(omega=1.5, quality=0.1, sigma=1.3),
    quasisep.Matern32(sigma=1.8, scale=1.5),
    quasisep.Matern52(sigma=1.8, scale=1.5),
    quasisep.Cosine(sigma=1.8, scale=1.5),
    1.5 * quasisep.Matern52(1.5) + 0.3 * quasisep.SHO(omega=2.0, quality=10.0),
    quasisep.Matern52(1.5) * quasisep.SHO(omega=1.5, quality=0.1),
]

# These kernels have a kink at zero lag, so we don't compare them to quadrature
KERNELS = SMOOTH_KERNELS + [
    quasisep.Celerite(1.1, 0.8, 0.9, 0.1),
    quasisep.Exp(sigma=1.8, scale=1.5),
    quasisep.CARMA(alpha=jnp.array([1.4, 2.3, 1.5]), beta=jnp.array([0.1, 0.5])),
]


@pytest.fixture(params=SMOOTH_KERNELS)
def smooth_kernel(request):
    return request.param


@pytest.fixture(params=KERNELS)
def kernel(request):
    return request.param


@pytest.fixture
def data():
    # Non-overlapping exposures with a mix of zero and finite lengths. These are
    # returned as NumPy arrays so that they are converted with the right
    # precision inside of the tests.
    random = np.random.default_rng(1234)
    N = 50
    gaps = random.uniform(0.05, 1.0, N)
    delta = random.uniform(0.0, 1.5, N)
    delta[::7] = 0.0
    end = np.cumsum(gaps + delta)
    t = end - 0.5 * delta
    y = np.sin(t)
    return (t, delta), y


def _quadrature(kernel, t1, delta1, t2, delta2, order=200):
    def nodes(t, delta):
        if delta == 0:
            return np.array([t]), np.array([1.0])
        x, w = np.polynomial.legendre.leggauss(order)
        return t + 0.5 * delta * x, 0.5 * w

    s1, w1 = nodes(t1, delta1)
    s2, w2 = nodes(t2, delta2)
    K = np.asarray(kernel(jnp.asarray(s1), jnp.asarray(s2)))
    return w1 @ K @ w2


@pytest.mark.parametrize(
    "t1,delta1,t2,delta2",
    [
        (0.0, 0.5, 2.0, 1.0),  # separated
        (0.0, 1.0, 0.3, 0.4),  # partially overlapping
        (0.0, 0.2, 0.05, 1.5),  # contained
        (1.0, 0.3, 1.0, 0.3),  # identical
        (0.0, 2.0, 0.1, 0.0),  # instantaneous inside an exposure
        (0.0, 0.0, 0.0, 0.7),  # instantaneous at an exposure midpoint
        (0.0, 0.0, 0.5, 0.0),  # both instantaneous
        (3.0, 0.4, 0.0, 0.8),  # reversed order
    ],
)
def test_integrated_evaluate(smooth_kernel, t1, delta1, t2, delta2):
    with jax.enable_x64(True):
        kernel = quasisep.Integrated(smooth_kernel)
        X1 = (jnp.asarray(t1), jnp.asarray(delta1))
        X2 = (jnp.asarray(t2), jnp.asarray(delta2))
        expected = _quadrature(smooth_kernel, t1, delta1, t2, delta2)
        assert_allclose(kernel.evaluate(X1, X2), expected)
        assert_allclose(kernel.evaluate(X2, X1), expected)
        if t1 == t2 and delta1 == delta2:
            assert_allclose(kernel.evaluate_diag(X1), expected)


def test_integrated_instantaneous(kernel):
    # With zero length exposures, we should recover the base kernel
    x = jnp.sort(jnp.asarray(np.random.default_rng(0).uniform(-3, 3, 20)))
    integrated = quasisep.Integrated(kernel)
    X = (x, jnp.zeros_like(x))
    assert_allclose(integrated(X, X), kernel(x, x))
    assert_allclose(integrated(x, x), kernel(x, x))
    assert_allclose(integrated(X), kernel(x))


def test_integrated_qsm(data, kernel):
    with jax.enable_x64(True):
        X, y = jax.tree_util.tree_map(jnp.asarray, data)
        integrated = quasisep.Integrated(kernel)
        K = integrated(X, X)
        assert_allclose(jnp.diag(K), integrated(X))
        assert_allclose(integrated.to_symm_qsm(X).to_dense(), K)
        assert_allclose(integrated.matmul(X, y), K @ y)

        # Instantaneous test points, including within the exposures
        t, delta = X
        t_test = jnp.linspace(t[0] - 1, t[-1] + 1, 237)
        X_test = (t_test, jnp.zeros_like(t_test))
        assert_allclose(integrated.matmul(X_test, X, y), integrated(X_test, X) @ y)

        # Finite exposure test points that don't overlap the training data
        start = t - 0.5 * delta
        end = t + 0.5 * delta
        t_test = jnp.concatenate(
            [jnp.array([t[0] - 1.0]), 0.5 * (end[:-1] + start[1:]), t[-1:] + 2.0]
        )
        delta_test = 0.5 * jnp.concatenate(
            [jnp.ones(1), start[1:] - end[:-1], jnp.ones(1)]
        )
        X_test = (t_test, delta_test)
        assert_allclose(integrated.matmul(X_test, X, y), integrated(X_test, X) @ y)


def test_integrated_gp(data, kernel):
    with jax.enable_x64(True):
        X, y = jax.tree_util.tree_map(jnp.asarray, data)
        integrated = quasisep.Integrated(kernel)
        gp = GaussianProcess(integrated, X, diag=0.1, solver=QuasisepSolver)
        dense = GaussianProcess(integrated, X, diag=0.1, solver=DirectSolver)
        assert_allclose(gp.log_probability(y), dense.log_probability(y))

        t, _ = X
        t_test = jnp.linspace(t[0] - 1, t[-1] + 1, 123)
        X_test = (t_test, jnp.zeros_like(t_test))
        mu, var = gp.predict(y, X_test, return_var=True)
        mu0, var0 = dense.predict(y, X_test, return_var=True)
        assert_allclose(mu, mu0)
        assert_allclose(var, var0)


def test_integrated_grad(data):
    with jax.enable_x64(True):
        X, y = jax.tree_util.tree_map(jnp.asarray, data)

        def loss(params, solver):
            kernel = quasisep.Integrated(
                quasisep.SHO(omega=params[0], quality=params[1], sigma=params[2])
            )
            gp = GaussianProcess(kernel, X, diag=0.1, solver=solver)
            return gp.log_probability(y)

        params = jnp.array([1.5, 3.5, 1.3])
        grad = jax.grad(loss)(params, QuasisepSolver)
        expected = jax.grad(loss)(params, DirectSolver)
        assert jnp.all(jnp.isfinite(grad))
        assert_allclose(grad, expected)


def test_integrated_long_exposures():
    # Exposures much longer than the timescale of the process
    with jax.enable_x64(True):
        base = quasisep.SHO(omega=1.0, quality=5.0)
        kernel = quasisep.Integrated(base)
        delta = 3000.0
        X = (jnp.asarray(0.0), jnp.asarray(delta))

        # For long exposures, the variance approaches 2 * int_0^inf k / delta
        Pinf = base.stationary_covariance()
        h = base.observation_model(0.0)
        F = base.design_matrix()
        expected = -2 * h @ jnp.linalg.solve(F, Pinf @ h) / delta
        assert_allclose(kernel.evaluate_diag(X), expected, rtol=1e-3)
        assert jnp.isfinite(kernel.evaluate(X, (jnp.asarray(delta + 5.0), X[1])))


def test_integrated_algebra(data):
    X, _ = jax.tree_util.tree_map(jnp.asarray, data)
    k1 = quasisep.Matern52(1.5)
    k2 = quasisep.SHO(omega=1.5, quality=3.5)
    kernel = 2.0 * quasisep.Integrated(k1) + quasisep.Integrated(k2)
    assert isinstance(kernel, quasisep.Integrated)
    assert_allclose(kernel(X, X), quasisep.Integrated(2.0 * k1 + k2)(X, X))
    assert sum([quasisep.Integrated(k1)]) is not None

    with pytest.raises(ValueError):
        quasisep.Integrated(k1) + k2
    with pytest.raises(ValueError):
        quasisep.Integrated(k1) * quasisep.Integrated(k2)
