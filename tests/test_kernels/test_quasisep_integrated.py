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


@pytest.fixture
def overlapping_data():
    # Randomly overlapping exposures, including some instantaneous ones
    random = np.random.default_rng(5)
    N = 60
    start = np.sort(random.uniform(0, 40, N))
    delta = random.exponential(2.0, N)
    delta[::9] = 0.0
    t = start + 0.5 * delta
    order = np.argsort(t + 0.5 * delta)
    t, delta = t[order], delta[order]
    y = np.sin(t) + random.normal(0, 0.1, N)
    return t, delta, y


def test_assign_lanes(overlapping_data):
    t, delta, _ = overlapping_data
    lane = quasisep.Integrated.assign_lanes(t, delta)
    start = t - 0.5 * delta
    end = t + 0.5 * delta

    # Exposures within a lane don't overlap or touch
    for k in range(lane.max() + 1):
        m = lane == k
        order = np.argsort(start[m])
        assert np.all(start[m][order][1:] > end[m][order][:-1])

    # The greedy assignment uses the minimum number of lanes: the maximum
    # number of exposures open at any start time
    depth = max(np.sum(np.logical_and(start <= s, end >= s)) for s in start)
    assert lane.max() + 1 == depth


def test_integrated_overlapping(overlapping_data, kernel):
    with jax.enable_x64(True):
        t, delta, y = overlapping_data
        lane = quasisep.Integrated.assign_lanes(t, delta)
        assert lane.max() > 1
        integrated = quasisep.Integrated(kernel, num_lanes=int(lane.max()) + 1)
        X = integrated.coords(t, delta, lane)
        K = integrated(X, X)
        assert_allclose(jnp.diag(K), integrated(X))
        assert_allclose(integrated.to_symm_qsm(X).to_dense(), K)

        gp = GaussianProcess(integrated, X, diag=0.1, solver=QuasisepSolver)
        dense = GaussianProcess(integrated, X, diag=0.1, solver=DirectSolver)
        assert_allclose(gp.log_probability(y), dense.log_probability(y))

        t_test = jnp.linspace(t[0] - 1, t[-1] + 1, 123)
        X_test = integrated.coords(t_test, jnp.zeros_like(t_test))
        mu, var = gp.predict(y, X_test, return_var=True)
        mu0, var0 = dense.predict(y, X_test, return_var=True)
        assert_allclose(mu, mu0)
        assert_allclose(var, var0)


def test_integrated_overlapping_evaluate(smooth_kernel):
    # The covariance between overlapping exposures doesn't depend on the lanes
    with jax.enable_x64(True):
        t = np.array([0.0, 0.4, 0.5])
        delta = np.array([1.0, 2.0, 0.0])
        integrated = quasisep.Integrated(smooth_kernel, num_lanes=3)
        X = integrated.coords(t, delta, np.arange(3))
        K = integrated(X, X)
        for i in range(3):
            for j in range(3):
                expected = _quadrature(smooth_kernel, t[i], delta[i], t[j], delta[j])
                assert_allclose(K[i, j], expected)


def test_integrated_long_gaps():
    # Large gaps between, and long overlapping exposures shouldn't overflow
    with jax.enable_x64(True):
        t = np.array([0.0, 1e6, 1e6 + 2, 3e6, 3e6 + 1500.0])
        delta = np.array([3000.0, 1.0, 5000.0, 0.5, 10.0])
        order = np.argsort(t + 0.5 * delta)
        t, delta = t[order], delta[order]
        lane = quasisep.Integrated.assign_lanes(t, delta)
        assert lane.max() == 1

        def loss(omega, solver):
            kernel = quasisep.Integrated(
                quasisep.SHO(omega=omega, quality=5.0), num_lanes=2
            )
            X = kernel.coords(t, delta, lane)
            gp = GaussianProcess(kernel, X, diag=0.1, solver=solver)
            return gp.log_probability(jnp.sin(jnp.asarray(t)))

        value, grad = jax.value_and_grad(loss)(1.0, QuasisepSolver)
        expected, expected_grad = jax.value_and_grad(loss)(1.0, DirectSolver)
        assert jnp.isfinite(value)
        assert jnp.isfinite(grad)
        assert_allclose(value, expected)
        assert_allclose(grad, expected_grad)


@pytest.mark.parametrize("num_insts", [1, 2, 3])
@pytest.mark.parametrize(
    "name,params",
    [
        ("SHO", {"omega": 0.0195, "quality": 7.63, "sigma": 0.59}),
        ("SHO", {"omega": 0.05, "quality": 0.3, "sigma": 1.2}),
        ("Matern52", {"scale": 40.0, "sigma": 1.5}),
    ],
)
def test_integrated_smolgp(num_insts, name, params):
    # Compare to the Kalman filter implementation in smolgp, with overlapping
    # exposures from multiple instruments
    smolgp = pytest.importorskip("smolgp")

    with jax.enable_x64(True):
        random = np.random.default_rng(42)
        texps = [30.0, 180.0, 75.0][:num_insts]
        cadences = [70.0, 210.0, 100.0][:num_insts]
        ts, deltas, insts = [], [], []
        for inst, (texp, cadence) in enumerate(zip(texps, cadences)):
            t = np.arange(cadence, 2000.0, cadence)
            t += random.uniform(-0.1, 0.1, len(t)) * cadence
            ts.append(t)
            deltas.append(np.full_like(t, texp))
            insts.append(np.full(len(t), inst))
        t = np.concatenate(ts)
        delta = np.concatenate(deltas)
        inst = np.concatenate(insts)
        order = np.argsort(t + 0.5 * delta)
        t, delta, inst = t[order], delta[order], inst[order]
        y = jnp.asarray(random.normal(size=len(t)))
        yerr = jnp.asarray(random.uniform(0.2, 0.5, len(t)))

        kernel = quasisep.Integrated(
            getattr(quasisep, name)(**params), num_lanes=num_insts
        )
        X = kernel.coords(t, delta, inst)
        gp = GaussianProcess(kernel, X, diag=yerr**2)

        expected_gp = smolgp.GaussianProcess(
            getattr(smolgp.kernels.integrated, f"Integrated{name}")(
                **params, num_insts=num_insts
            ),
            (jnp.asarray(t), jnp.asarray(delta), jnp.asarray(inst)),
            noise=yerr**2,
        )
        assert_allclose(gp.log_probability(y), expected_gp.log_probability(y))

        t_test = jnp.linspace(0.0, 2100.0, 250)
        mu, var = gp.predict(
            y, kernel.coords(t_test, jnp.zeros_like(t_test)), return_var=True
        )
        expected_mu, expected_var = expected_gp.predict(
            (t_test, jnp.zeros_like(t_test), jnp.zeros(len(t_test), dtype=int)),
            y=y,
            return_var=True,
        )
        assert_allclose(mu, expected_mu)
        assert_allclose(var, expected_var, atol=1e-6)


def test_integrated_lane_errors():
    k = quasisep.Matern52(1.5)
    with pytest.raises(ValueError):
        quasisep.Integrated(k, num_lanes=2) + quasisep.Integrated(k)
    with pytest.raises(ValueError):
        quasisep.Integrated(k)((jnp.zeros(3), jnp.ones(3), jnp.zeros(3, dtype=int)))
