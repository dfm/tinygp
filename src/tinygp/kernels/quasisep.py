"""
The kernels implemented in this subpackage are used with the
:class:`tinygp.solvers.QuasisepSolver` to allow scalable GP computations by
exploting quasiseparable structure in the relevant matrices (see
:ref:`api-solvers-quasisep` for more technical details). For now, these methods
are experimental, so you may find the documentation patchy in places. You are
encouraged to `open issues or pull requests
<https://github.com/dfm/tinygp/issues>`_ as you find gaps.
"""

from __future__ import annotations

__all__ = [
    "Quasisep",
    "Wrapper",
    "Sum",
    "Product",
    "Scale",
    "Celerite",
    "SHO",
    "Exp",
    "Matern32",
    "Matern52",
    "Cosine",
    "CARMA",
    "Integrated",
]

from abc import abstractmethod
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import block_diag as jsp_block_diag

from tinygp.helpers import JAXArray
from tinygp.kernels.base import Kernel
from tinygp.solvers.quasisep.block import Block, ensure_dense
from tinygp.solvers.quasisep.core import DiagQSM, StrictLowerTriQSM, SymmQSM
from tinygp.solvers.quasisep.general import GeneralQSM


def _matrix_transpose(matrix: JAXArray) -> JAXArray:
    if isinstance(matrix, Block):
        return matrix.mT
    return jnp.swapaxes(matrix, -1, -2)


class Quasisep(Kernel):
    """The base class for all quasiseparable kernels

    Instead of directly implementing the ``p``, ``q``, and ``a`` elements of the
    :class:`tinygp.solvers.quasisep.core.StrictLowerQSM`, this class implements
    ``h``, ``Pinf``, and ``A``, where:

    - ``q = h.T @ Pinf.T``,
    - ``p = h.T @ A.T``, and
    - ``a = A.T``.

    This notation follows the notation from state space models for stochastic
    differential equations, and so far it seems like a good way to specify these
    models, but these details are subject to change in future versions of
    ``tinygp``.

    For processes where the prior covariance of the state isn't the same at
    every coordinate, subclasses can override :func:`Quasisep.state_covariance`
    (and, if needed, :func:`Quasisep.state_observation_covariance`), and then
    ``q = h.T @ P(X)`` is used in place of ``Pinf``.
    """

    @abstractmethod
    def design_matrix(self) -> JAXArray:
        """The design matrix for the process"""
        raise NotImplementedError

    @abstractmethod
    def stationary_covariance(self) -> JAXArray:
        """The stationary covariance of the process"""
        raise NotImplementedError

    @abstractmethod
    def observation_model(self, X: JAXArray) -> JAXArray:
        """The observation model for the process"""
        raise NotImplementedError

    @abstractmethod
    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        """The adjoint transition matrix between two coordinates.

        If a column-state mean propagates from ``X1`` to ``X2`` as
        ``m2 = F @ m1``, this method must return ``F.T``. Equivalently, tinygp's
        Kalman implementation propagates means using
        ``transition_matrix(X1, X2).T @ m1``.
        """
        raise NotImplementedError

    def coord_to_sortable(self, X: JAXArray) -> JAXArray:
        """A helper function used to convert coordinates to sortable 1-D values

        By default, this is the identity, but in cases where ``X`` is structured
        (e.g. multivariate inputs), this can be used to appropriately unwrap
        that structure.
        """
        return X

    def state_covariance(self, X: JAXArray) -> JAXArray:
        """The prior covariance of the state at the coordinate ``X``

        By default, this is :func:`Quasisep.stationary_covariance`, but it can
        be overridden for processes where the state isn't stationary (see
        :class:`Integrated` for an example).
        """
        del X
        return self.stationary_covariance()

    def state_observation_covariance(self, X_state: JAXArray, X: JAXArray) -> JAXArray:
        """The covariance between the state at ``X_state`` and the process at ``X``

        This is used for the upper generators of the rectangular quasiseparable
        matrices needed for prediction, and it can assume that ``X`` does not
        sort after ``X_state``. By default, the state at ``X`` is propagated
        forward to ``X_state``, but this can be overridden for processes where
        the observation at ``X`` isn't conditionally independent of the state at
        ``X_state`` given the state at ``X``.
        """
        h = self.observation_model(X)
        return h @ self.state_covariance(X) @ self.transition_matrix(X, X_state)

    def to_symm_qsm(self, X: JAXArray) -> SymmQSM:
        """The symmetric quasiseparable representation of this kernel"""
        a = jax.vmap(self.transition_matrix)(
            jax.tree_util.tree_map(lambda y: jnp.concatenate([y[:1], y[:-1]]), X), X
        )
        h = jax.vmap(self.observation_model)(X)
        hP = jax.vmap(lambda h, x: h @ self.state_covariance(x))(h, X)
        d = jnp.sum(hP * h, axis=1)
        a = _matrix_transpose(a)
        p = jax.vmap(lambda x, y: x @ y)(h, a)
        # The state covariance is symmetric so hP is also the right generator
        # required by the forward-oriented representation.
        q = hP
        return SymmQSM(diag=DiagQSM(d=d), lower=StrictLowerTriQSM(p=p, q=q, a=a))

    def to_general_qsm(self, X1: JAXArray, X2: JAXArray) -> GeneralQSM:
        """The generalized quasiseparable representation of this kernel"""
        sortable = jax.vmap(self.coord_to_sortable)
        idx = jnp.searchsorted(sortable(X2), sortable(X1), side="right") - 1

        Xs = jax.tree_util.tree_map(lambda x: jnp.concatenate([x[:1], x[:-1]]), X2)
        a_adjoint = jax.vmap(self.transition_matrix)(Xs, X2)
        a = _matrix_transpose(a_adjoint)
        h1 = jax.vmap(self.observation_model)(X1)
        h2 = jax.vmap(self.observation_model)(X2)

        ql = jax.vmap(lambda h, x: h @ self.state_covariance(x))(h2, X2)
        pl = h1
        pu = h2

        i = jnp.clip(idx, 0, ql.shape[0] - 1)
        Xi = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[i], X2)
        transition = jax.vmap(self.transition_matrix)(Xi, X1)
        pl = jax.vmap(lambda x, y: x @ y.T)(pl, transition)

        i = jnp.clip(idx + 1, 0, pu.shape[0] - 1)
        Xi = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[i], X2)
        qu = jax.vmap(self.state_observation_covariance)(Xi, X1)

        return GeneralQSM(pl=pl, ql=ql, pu=pu, qu=qu, a=a, idx=idx)

    def matmul(
        self,
        X1: JAXArray,
        X2: JAXArray | None = None,
        y: JAXArray | None = None,
    ) -> JAXArray:
        if y is None:
            assert X2 is not None
            y = X2
            X2 = None

        if X2 is None:
            return self.to_symm_qsm(X1) @ y

        else:
            return self.to_general_qsm(X1, X2) @ y

    def __add__(self, other: Kernel | JAXArray) -> Kernel:
        if not isinstance(other, Quasisep):
            raise ValueError(
                "Quasisep kernels can only be added to other Quasisep kernels"
            )
        return Sum(self, other)

    def __radd__(self, other: Any) -> Kernel:
        # We'll hit this first branch when using the `sum` function
        if other == 0:
            return self
        if not isinstance(other, Quasisep):
            raise ValueError(
                "Quasisep kernels can only be added to other Quasisep kernels"
            )
        return Sum(other, self)

    def __mul__(self, other: Kernel | JAXArray) -> Kernel:
        if isinstance(other, Quasisep):
            return Product(self, other)
        if isinstance(other, Kernel) or jnp.ndim(other) != 0:
            raise ValueError(
                "Quasisep kernels can only be multiplied by scalars and other "
                "Quasisep kernels"
            )
        return Scale(kernel=self, scale=other)

    def __rmul__(self, other: Any) -> Kernel:
        if isinstance(other, Quasisep):
            return Product(other, self)
        if isinstance(other, Kernel) or jnp.ndim(other) != 0:
            raise ValueError(
                "Quasisep kernels can only be multiplied by scalars and other "
                "Quasisep kernels"
            )
        return Scale(kernel=self, scale=other)

    def evaluate(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        """The kernel evaluated via the quasiseparable representation"""
        h1 = self.observation_model(X1)
        h2 = self.observation_model(X2)
        return jnp.where(
            self.coord_to_sortable(X1) < self.coord_to_sortable(X2),
            h2 @ self.transition_matrix(X1, X2).T @ self.state_covariance(X1) @ h1,
            h1 @ self.transition_matrix(X2, X1).T @ self.state_covariance(X2) @ h2,
        )

    def evaluate_diag(self, X: JAXArray) -> JAXArray:
        """For quasiseparable kernels, the variance is simple to compute"""
        h = self.observation_model(X)
        return h @ self.state_covariance(X) @ h


class Wrapper(Quasisep):
    """A base class for wrapping kernels with some custom implementations"""

    kernel: Quasisep

    def coord_to_sortable(self, X: JAXArray) -> JAXArray:
        return self.kernel.coord_to_sortable(X)

    def design_matrix(self) -> JAXArray:
        return self.kernel.design_matrix()

    def stationary_covariance(self) -> JAXArray:
        return self.kernel.stationary_covariance()

    def observation_model(self, X: JAXArray) -> JAXArray:
        return self.kernel.observation_model(self.coord_to_sortable(X))

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        return self.kernel.transition_matrix(
            self.coord_to_sortable(X1), self.coord_to_sortable(X2)
        )


class Sum(Quasisep):
    """A helper to represent the sum of two quasiseparable kernels

    Args:
        kernel1: The first kernel.
        kernel2: The second kernel.
        use_block: If ``True`` (default), use :class:`Block` diagonal matrices
            for the transition matrices, design matrices, and stationary
            covariance. If ``False``, use dense ``block_diag`` representations
            instead, which avoids compatibility issues with some operations
            (e.g. banded noise, product kernels) at a small performance cost
            for the state-space matrices.
    """

    kernel1: Quasisep
    kernel2: Quasisep
    use_block: bool = eqx.field(static=True, default=True)

    def coord_to_sortable(self, X: JAXArray) -> JAXArray:
        """We assume that both kernels use the same coordinates"""
        return self.kernel1.coord_to_sortable(X)

    def _block_or_dense(self, m1: JAXArray, m2: JAXArray) -> JAXArray:
        if not self.use_block:
            return jsp_block_diag(m1, m2)

        # Ensure we don't nest Block objects to fix Issue #265
        blocks1 = m1.blocks if isinstance(m1, Block) else (m1,)
        blocks2 = m2.blocks if isinstance(m2, Block) else (m2,)
        return Block(*blocks1, *blocks2)

    def design_matrix(self) -> JAXArray:
        return self._block_or_dense(
            self.kernel1.design_matrix(), self.kernel2.design_matrix()
        )

    def stationary_covariance(self) -> JAXArray:
        return self._block_or_dense(
            self.kernel1.stationary_covariance(),
            self.kernel2.stationary_covariance(),
        )

    def state_covariance(self, X: JAXArray) -> JAXArray:
        return self._block_or_dense(
            self.kernel1.state_covariance(X),
            self.kernel2.state_covariance(X),
        )

    def observation_model(self, X: JAXArray) -> JAXArray:
        return jnp.concatenate(
            (
                self.kernel1.observation_model(X),
                self.kernel2.observation_model(X),
            )
        )

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        return self._block_or_dense(
            self.kernel1.transition_matrix(X1, X2),
            self.kernel2.transition_matrix(X1, X2),
        )


class Product(Quasisep):
    """A helper to represent the product of two quasiseparable kernels"""

    kernel1: Quasisep
    kernel2: Quasisep

    def coord_to_sortable(self, X: JAXArray) -> JAXArray:
        """We assume that both kernels use the same coordinates"""
        return self.kernel1.coord_to_sortable(X)

    def design_matrix(self) -> JAXArray:
        F1 = self.kernel1.design_matrix()
        F2 = self.kernel2.design_matrix()
        return _prod_helper(F1, jnp.eye(F2.shape[0])) + _prod_helper(
            jnp.eye(F1.shape[0]), F2
        )

    def stationary_covariance(self) -> JAXArray:
        return _prod_helper(
            self.kernel1.stationary_covariance(),
            self.kernel2.stationary_covariance(),
        )

    def state_covariance(self, X: JAXArray) -> JAXArray:
        return _prod_helper(
            self.kernel1.state_covariance(X),
            self.kernel2.state_covariance(X),
        )

    def observation_model(self, X: JAXArray) -> JAXArray:
        return _prod_helper(
            self.kernel1.observation_model(X),
            self.kernel2.observation_model(X),
        )

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        return _prod_helper(
            self.kernel1.transition_matrix(X1, X2),
            self.kernel2.transition_matrix(X1, X2),
        )


class Scale(Wrapper):
    """The product of a scalar and a quasiseparable kernel"""

    scale: JAXArray | float

    def stationary_covariance(self) -> JAXArray:
        return self.scale * self.kernel.stationary_covariance()

    def state_covariance(self, X: JAXArray) -> JAXArray:
        return self.scale * self.kernel.state_covariance(X)


class Celerite(Quasisep):
    r"""The baseline kernel from the ``celerite`` package

    This form of the kernel was introduced by `Foreman-Mackey et al. (2017)
    <https://arxiv.org/abs/1703.09710>`_, and implemented in the `celerite
    <https://celerite.readthedocs.io>`_ package. It shouldn't generally be used
    on its own, and other kernels described in this subpackage should generally
    be preferred.

    This kernel takes the form:

    .. math::

        k(\tau)=\exp(-c\,\tau)\,\left[a\,\cos(d\,\tau)+b\,\sin(d\,\tau)\right]

    for :math:`\tau = |x_i - x_j|`.

    In order to be positive definite, the parameters of this kernel must satisfy
    :math:`a\,c - b\,d > 0`, and you will see NaNs if you use parameters that
    don't satisfy this relationship.
    """

    a: JAXArray | float
    b: JAXArray | float
    c: JAXArray | float
    d: JAXArray | float

    def design_matrix(self) -> JAXArray:
        return jnp.array([[-self.c, -self.d], [self.d, -self.c]])

    def stationary_covariance(self) -> JAXArray:
        c = self.c
        d = self.d
        return jnp.array(
            [
                [1, -c / d],
                [-c / d, 1 + 2 * jnp.square(c) / jnp.square(d)],
            ]
        )

    def observation_model(self, X: JAXArray) -> JAXArray:
        del X
        a = self.a
        b = self.b
        c = self.c
        d = self.d
        c2 = jnp.square(c)
        d2 = jnp.square(d)
        s2 = c2 + d2
        h2_2 = d2 * (a * c - b * d) / (2 * c * s2)
        h2 = jnp.sqrt(h2_2)
        h1 = (c * h2 - jnp.sqrt(a * d2 - s2 * h2_2)) / d
        return jnp.array([h1, h2])

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        dt = X2 - X1
        cos = jnp.cos(self.d * dt)
        sin = jnp.sin(self.d * dt)
        return jnp.exp(-self.c * dt) * jnp.array([[cos, -sin], [sin, cos]]).T


class SHO(Quasisep):
    r"""The damped, driven simple harmonic oscillator kernel

    This form of the kernel was introduced by `Foreman-Mackey et al. (2017)
    <https://arxiv.org/abs/1703.09710>`_, and it takes the form:

    .. math::

        k(\tau) = \sigma^2\,\exp\left(-\frac{\omega\,\tau}{2\,Q}\right)
        \left\{\begin{array}{ll}
            1 + \omega\,\tau & \mbox{for } Q = 1/2 \\
            \cosh(f\,\omega\,\tau/2\,Q) + \sinh(f\,\omega\,\tau/2\,Q)/f
                & \mbox{for } Q < 1/2 \\
            \cos(g\,\omega\,\tau/2\,Q) + \sin(g\,\omega\,\tau/2\,Q)/g
                & \mbox{for } Q > 1/2
        \end{array}\right.

    for :math:`\tau = |x_i - x_j|`, :math:`f = \sqrt{1 - 4\,Q^2}`, and
    :math:`g = \sqrt{4\,Q^2 - 1}`.

    Args:
        omega: The parameter :math:`\omega`.
        quality: The parameter :math:`Q`.
        sigma (optional): The parameter :math:`\sigma`. Defaults to a value of
            1. Specifying the explicit value here provides a slight performance
            boost compared to independently multiplying the kernel with a
            prefactor.
    """

    omega: JAXArray | float
    quality: JAXArray | float
    sigma: JAXArray | float = eqx.field(default_factory=lambda: jnp.ones(()))

    def design_matrix(self) -> JAXArray:
        return jnp.array(
            [[0, 1], [-jnp.square(self.omega), -self.omega / self.quality]]
        )

    def stationary_covariance(self) -> JAXArray:
        return jnp.diag(jnp.array([1, jnp.square(self.omega)]))

    def observation_model(self, X: JAXArray) -> JAXArray:
        del X
        return jnp.array([self.sigma, 0])

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        dt = X2 - X1
        w = self.omega
        q = self.quality

        def critical(dt: JAXArray) -> JAXArray:
            return jnp.exp(-w * dt) * jnp.array(
                [[1 + w * dt, -jnp.square(w) * dt], [dt, 1 - w * dt]]
            )

        def underdamped(dt: JAXArray) -> JAXArray:
            f = jnp.sqrt(jnp.maximum(4 * jnp.square(q) - 1, 0))
            arg = 0.5 * f * w * dt / q
            sin = jnp.sin(arg)
            cos = jnp.cos(arg)
            return jnp.exp(-0.5 * w * dt / q) * jnp.array(
                [
                    [cos + sin / f, -2 * q * w * sin / f],
                    [2 * q * sin / (w * f), cos - sin / f],
                ]
            )

        def overdamped(dt: JAXArray) -> JAXArray:
            f = jnp.sqrt(jnp.maximum(1 - 4 * jnp.square(q), 0))
            arg = 0.5 * f * w * dt / q
            sinh = jnp.sinh(arg)
            cosh = jnp.cosh(arg)
            return jnp.exp(-0.5 * w * dt / q) * jnp.array(
                [
                    [cosh + sinh / f, -2 * q * w * sinh / f],
                    [2 * q * sinh / (w * f), cosh - sinh / f],
                ]
            )

        return jax.lax.cond(
            jnp.allclose(q, 0.5),
            critical,
            lambda dt: jax.lax.cond(q > 0.5, underdamped, overdamped, dt),
            dt,
        )


class Exp(Quasisep):
    r"""A scalable implementation of :class:`tinygp.kernels.stationary.Exp`

    This kernel takes the form:

    .. math::

        k(\tau)=\sigma^2\,\exp\left(-\frac{\tau}{\ell}\right)

    for :math:`\tau = |x_i - x_j|`.

    Args:
        scale: The parameter :math:`\ell`.
        sigma (optional): The parameter :math:`\sigma`. Defaults to a value of
            1. Specifying the explicit value here provides a slight performance
            boost compared to independently multiplying the kernel with a
            prefactor.
    """

    scale: JAXArray | float
    sigma: JAXArray | float = eqx.field(default_factory=lambda: jnp.ones(()))

    def design_matrix(self) -> JAXArray:
        return jnp.array([[-1 / self.scale]])

    def stationary_covariance(self) -> JAXArray:
        return jnp.ones((1, 1))

    def observation_model(self, X: JAXArray) -> JAXArray:
        del X
        return jnp.array([self.sigma])

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        dt = X2 - X1
        return jnp.exp(-dt[None, None] / self.scale)


class Matern32(Quasisep):
    r"""A scalable implementation of :class:`tinygp.kernels.stationary.Matern32`

    This kernel takes the form:

    .. math::

        k(\tau)=\sigma^2\,\left(1+f\,\tau\right)\,\exp(-f\,\tau)

    for :math:`\tau = |x_i - x_j|` and :math:`f = \sqrt{3} / \ell`.

    Args:
        scale: The parameter :math:`\ell`.
        sigma (optional): The parameter :math:`\sigma`. Defaults to a value of
            1. Specifying the explicit value here provides a slight performance
            boost compared to independently multiplying the kernel with a
            prefactor.
    """

    scale: JAXArray | float
    sigma: JAXArray | float = eqx.field(default_factory=lambda: jnp.ones(()))

    def noise(self) -> JAXArray:
        f = np.sqrt(3) / self.scale
        return 4 * f**3

    def design_matrix(self) -> JAXArray:
        f = np.sqrt(3) / self.scale
        return jnp.array([[0, 1], [-jnp.square(f), -2 * f]])

    def stationary_covariance(self) -> JAXArray:
        return jnp.diag(jnp.array([1, 3 / jnp.square(self.scale)]))

    def observation_model(self, X: JAXArray) -> JAXArray:
        return jnp.array([self.sigma, 0])

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        dt = X2 - X1
        f = np.sqrt(3) / self.scale
        return jnp.exp(-f * dt) * jnp.array(
            [[1 + f * dt, -jnp.square(f) * dt], [dt, 1 - f * dt]]
        )


class Matern52(Quasisep):
    r"""A scalable implementation of :class:`tinygp.kernels.stationary.Matern52`

    This kernel takes the form:

    .. math::

        k(\tau)=\sigma^2\,\left(1+f\,\tau + \frac{f^2\,\tau^2}{3}\right)
            \,\exp(-f\,\tau)

    for :math:`\tau = |x_i - x_j|` and :math:`f = \sqrt{5} / \ell`.

    Args:
        scale: The parameter :math:`\ell`.
        sigma (optional): The parameter :math:`\sigma`. Defaults to a value of
            1. Specifying the explicit value here provides a slight performance
            boost compared to independently multiplying the kernel with a
            prefactor.
    """

    scale: JAXArray | float
    sigma: JAXArray | float = eqx.field(default_factory=lambda: jnp.ones(()))

    def design_matrix(self) -> JAXArray:
        f = np.sqrt(5) / self.scale
        f2 = jnp.square(f)
        return jnp.array([[0, 1, 0], [0, 0, 1], [-f2 * f, -3 * f2, -3 * f]])

    def stationary_covariance(self) -> JAXArray:
        f = np.sqrt(5) / self.scale
        f2 = jnp.square(f)
        f2o3 = f2 / 3
        return jnp.array([[1, 0, -f2o3], [0, f2o3, 0], [-f2o3, 0, jnp.square(f2)]])

    def observation_model(self, X: JAXArray) -> JAXArray:
        del X
        return jnp.array([self.sigma, 0, 0])

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        dt = X2 - X1
        f = np.sqrt(5) / self.scale
        f2 = jnp.square(f)
        d2 = jnp.square(dt)
        return jnp.exp(-f * dt) * jnp.array(
            [
                [
                    0.5 * f2 * d2 + f * dt + 1,
                    -0.5 * f * f2 * d2,
                    0.5 * f2 * f * dt * (f * dt - 2),
                ],
                [
                    dt * (f * dt + 1),
                    -f2 * d2 + f * dt + 1,
                    f2 * dt * (f * dt - 3),
                ],
                [
                    0.5 * d2,
                    0.5 * dt * (2 - f * dt),
                    0.5 * f2 * d2 - 2 * f * dt + 1,
                ],
            ]
        )


class Cosine(Quasisep):
    r"""A scalable implementation of :class:`tinygp.kernels.stationary.Cosine`

    This kernel takes the form:

    .. math::

        k(\tau)=\sigma^2\,\cos(-2\,\pi\,\tau/\ell)

    for :math:`\tau = |x_i - x_j|`.

    Args:
        scale: The parameter :math:`\ell`.
        sigma (optional): The parameter :math:`\sigma`. Defaults to a value of
            1. Specifying the explicit value here provides a slight performance
            boost compared to independently multiplying the kernel with a
            prefactor.
    """

    scale: JAXArray | float
    sigma: JAXArray | float = eqx.field(default_factory=lambda: jnp.ones(()))

    def design_matrix(self) -> JAXArray:
        f = 2 * np.pi / self.scale
        return jnp.array([[0, -f], [f, 0]])

    def stationary_covariance(self) -> JAXArray:
        return jnp.eye(2)

    def observation_model(self, X: JAXArray) -> JAXArray:
        return jnp.array([self.sigma, 0])

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        dt = X2 - X1
        f = 2 * np.pi / self.scale
        cos = jnp.cos(f * dt)
        sin = jnp.sin(f * dt)
        return jnp.array([[cos, sin], [-sin, cos]])


def _prod_helper(a1: JAXArray, a2: JAXArray) -> JAXArray:
    a1 = ensure_dense(a1)
    a2 = ensure_dense(a2)
    i, j = np.meshgrid(np.arange(a1.shape[0]), np.arange(a2.shape[0]))
    i = i.flatten()
    j = j.flatten()
    if a1.ndim == 1:
        return a1[i] * a2[j]
    elif a1.ndim == 2:
        return a1[i[:, None], i[None, :]] * a2[j[:, None], j[None, :]]
    else:
        raise NotImplementedError


class CARMA(Quasisep):
    r"""A continuous-time autoregressive moving average (CARMA) process kernel

    This process has the power spectrum density (PSD)

    .. math::

        P(\omega) = \sigma^2\,\frac{|\sum_{q} \beta_q\,(i\,\omega)^q|^2}{|\sum_{p}
            \alpha_p\,(i\,\omega)^p|^2}

    defined following Equation 1 in `Kelly et al. (2014)
    <https://arxiv.org/abs/1402.5978>`_, where :math:`\alpha_p` and :math:`\beta_0`
    are set to 1. In this implementation, we absorb :math:`\sigma` into the
    definition of :math:`\beta` parameters. That is :math:`\beta_{new}` =
    :math:`\beta * \sigma`.

    .. note::
        To construct a stationary CARMA kernel/process, the roots of the
        characteristic polynomials for Equation 1 in `Kelly et al. (2014)` must
        have negative real parts. This condition can be met automatically by
        requiring positive input parameters when instantiating the kernel using
        the :func:`init` method for CARMA(1,0), CARMA(2,0), and CARMA(2,1)
        models or by requiring positive input parameters when instantiating the
        kernel using the :func:`from_quads` method.

    .. note:: Implementation details

        The logic behind this implementation is simple---finding the correct
        combination of real/complex exponential kernels that resembles the
        autocovariance function of the CARMA model. Note that the order also
        matters. This task is achieved using the `acvf` method. Then the rest
        is copied from the `Exp` and `Celerite` kernel.

        Given the requirement of negative roots for stationarity, the
        `from_quads` method is implemented to facilitate consturcting
        stationary higher-order CARMA models beyond CARMA(2,1). The inputs for
        `from_quads` are the coefficients of the quadratic equations factorized
        out of the full characteristic polynomial. `poly2quads` is used to
        factorize a polynomial into a product of said quadractic equations, and
        `quads2poly` is used for the reverse process.

        One last trick is the use of `_real_mask`, `_complex_mask`, and
        `complex_select`, which are arrays of 0s and 1s. They are implemented
        to avoid control flows. More specifically, some intermediate quantities
        are computed regardless, but are only used if there is a matching real
        or complex exponential kernel for the specific CARMA kernel.

    Args:
        alpha: The parameter :math:`\alpha` in the definition above, exlcuding
            :math:`\alpha_p`. This should be an array of length `p`.
        beta: The product of parameters :math:`\beta` and parameter :math:`\sigma`
            in the definition above. This should be an array of length `q+1`,
            where `q+1 <= p`.
    """

    alpha: JAXArray
    beta: JAXArray
    sigma: JAXArray
    arroots: JAXArray
    acf: JAXArray
    _real_mask: JAXArray
    _complex_mask: JAXArray
    _complex_select: JAXArray
    obsmodel: JAXArray

    def __init__(self, alpha: Any, beta: Any):
        sigma = jnp.ones(())
        alpha = jnp.atleast_1d(jnp.asarray(alpha))
        beta = jnp.atleast_1d(jnp.asarray(beta))
        assert alpha.ndim == 1
        assert beta.ndim == 1
        p = alpha.shape[0]
        assert beta.shape[0] <= p

        # Find acvf using Eqn. 4 in Kelly+14, giving the correct combination of
        # real/complex exponential kernels
        arroots = carma_roots(jnp.append(alpha, 1.0))
        acf = carma_acvf(arroots, alpha, beta * sigma)

        # Mask for real/complex exponential kernels
        _real_mask = jnp.abs(arroots.imag) < 10 * jnp.finfo(arroots.imag.dtype).eps
        _complex_mask = ~_real_mask
        complex_idx = jnp.cumsum(_complex_mask) * _complex_mask
        _complex_select = _complex_mask * complex_idx % 2

        # Construct the obsservation model => real + complex
        om_real = jnp.sqrt(jnp.abs(acf.real))

        a, b, c, d = (
            2 * acf.real,
            2 * acf.imag,
            -arroots.real,
            -arroots.imag,
        )
        c2 = jnp.square(c)
        d2 = jnp.square(d)
        s2 = c2 + d2
        denom = jnp.where(_real_mask, 1.0, 2 * c * s2)
        h2_2 = d2 * (a * c - b * d) / denom
        h2 = jnp.sqrt(h2_2)
        denom = jnp.where(_real_mask, 1.0, d)
        h1 = (c * h2 - jnp.sqrt(a * d2 - s2 * h2_2)) / denom
        om_complex = jnp.array([h1, h2])

        # for complex roots, every conjugate pair match one full celerite term,
        # so, every other entry from om_complex is used.
        # same logic as for _complex_select
        self.obsmodel = jnp.where(_real_mask, om_real, jnp.ravel(om_complex)[::2])

        self.alpha = alpha
        self.beta = beta
        self.sigma = sigma
        self.arroots = arroots
        self.acf = acf
        self._real_mask = _real_mask
        self._complex_mask = _complex_mask
        self._complex_select = _complex_select

    @classmethod
    def init(cls, alpha: JAXArray, beta: JAXArray) -> CARMA:
        return cls(alpha, beta)

    @classmethod
    def from_quads(
        cls, alpha_quads: JAXArray, beta_quads: JAXArray, beta_mult: JAXArray
    ) -> CARMA:
        r"""Construct a CARMA kernel using the roots of its characteristic polynomials

        The roots can be parameterized as the 0th and 1st order coefficients of a set
        of quadratic equations (2nd order coefficient equals 1). The product of
        those quadratic equations gives the characteristic polynomials of CARMA.
        The input of this method are said coefficients of the quadratic equations.
        See Equation 30 in `Kelly et al. (2014) <https://arxiv.org/abs/1402.5978>`_.
        for more detail.

        Args:
            alpha_quads: Coefficients of the auto-regressive (AR) quadratic
                equations corresponding to the :math:`\alpha` parameters. This should
                be an array of length `p`.
            beta_quads: Coefficients of the moving-average (MA) quadratic
                equations corresponding to the :math:`\beta` parameters. This should
                be an array of length `q`.
            beta_mult: A multiplier of the MA coefficients, equivalent to
                :math:`\beta_q`---the last entry of the :math:`\beta` parameters input
                to the :func:`init` method.
        """

        alpha_quads = jnp.atleast_1d(alpha_quads)
        beta_quads = jnp.atleast_1d(beta_quads)
        beta_mult = jnp.atleast_1d(beta_mult)

        alpha = carma_quads2poly(jnp.append(alpha_quads, jnp.array([1.0])))[:-1]
        beta = carma_quads2poly(jnp.append(beta_quads, beta_mult))

        return cls(alpha, beta)

    def design_matrix(self) -> JAXArray:
        # for real exponential components
        dm_real = jnp.diag(self.arroots.real * self._real_mask)

        # for complex exponential components
        dm_complex_diag = jnp.diag(self.arroots.real * self._complex_mask)

        # upper triangle entries
        dm_complex_u = jnp.diag((self.arroots.imag * self._complex_select)[:-1], k=1)

        return dm_real + dm_complex_diag + -dm_complex_u.T + dm_complex_u

    def stationary_covariance(self) -> JAXArray:
        p = self.acf.shape[0]

        # for real exponential components
        diag = jnp.diag(jnp.where(self.acf.real > 0, jnp.ones(p), -jnp.ones(p)))

        # for complex exponential components
        denom = jnp.where(self._real_mask, 1.0, self.arroots.imag)
        diag_complex = jnp.diag(
            2
            * jnp.square(
                self.arroots.real
                / denom
                * jnp.roll(self._complex_select, 1)
                * self._complex_mask
            )
        )
        c_over_d = self.arroots.real / denom

        # upper triangular entries
        sc_complex_u = jnp.diag((-c_over_d * self._complex_select)[:-1], k=1)

        return diag + diag_complex + sc_complex_u + sc_complex_u.T

    def observation_model(self, X: JAXArray) -> JAXArray:
        del X
        return self.obsmodel

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        dt = X2 - X1
        c = -self.arroots.real
        d = -self.arroots.imag
        decay = jnp.exp(-c * dt)
        sin = jnp.sin(d * dt)

        tm_real = jnp.diag(decay * self._real_mask)
        tm_complex_diag = jnp.diag(decay * jnp.cos(d * dt) * self._complex_mask)
        tm_complex_u = jnp.diag(
            (decay * sin * self._complex_select)[:-1],
            k=1,
        )

        return tm_real + tm_complex_diag + -tm_complex_u.T + tm_complex_u


@jax.jit
def carma_roots(poly_coeffs: JAXArray) -> JAXArray:
    roots = jnp.roots(poly_coeffs[::-1], strip_zeros=False)
    return roots[jnp.argsort(roots.real)]


@jax.jit
def carma_quads2poly(quads_coeffs: JAXArray) -> JAXArray:
    """Expand a product of quadractic equations into a polynomial

    Args:
        quads_coeffs: The 0th and 1st order coefficients of the quadractic
            equations. The last entry is a multiplier, which corresponds
            to the coefficient of the highest order term in the output full
            polynomial.

    Returns:
        Coefficients of the full polynomial. The first entry corresponds to
        the lowest order term.
    """

    size = quads_coeffs.shape[0] - 1
    remain = size % 2
    nPair = size // 2
    mult_f = quads_coeffs[-1:]  # The coeff of highest order term in the output

    poly = jax.lax.cond(
        remain == 1,
        lambda x: jnp.array([1.0, x]),
        lambda _: jnp.array([0.0, 1.0]),
        quads_coeffs[-2],
    )
    poly = poly[-remain + 1 :]

    for p in jnp.arange(nPair):
        poly = jnp.convolve(
            poly,
            jnp.append(
                jnp.array([quads_coeffs[p * 2], quads_coeffs[p * 2 + 1]]),
                jnp.ones((1,)),
            )[::-1],
        )

    # the returned is low->high following Kelly+14
    return poly[::-1] * mult_f


def carma_poly2quads(poly_coeffs: JAXArray) -> JAXArray:
    """Factorize a polynomial into a product of quadratic equations

    Args:
        poly_coeffs: Coefficients of the input characteristic polynomial. The
            first entry corresponds to the lowest order term.

    Returns:
        The 0th and 1st order coefficients of the quadractic equations. The last
        entry is a multiplier, which corresponds to the coefficient of the highest
        order term in the full polynomial.
    """

    quads = jnp.empty(0)
    mult_f = poly_coeffs[-1]
    roots = carma_roots(poly_coeffs / mult_f)
    odd = bool(len(roots) & 0x1)

    rootsComp = roots[roots.imag != 0]
    rootsReal = roots[roots.imag == 0]
    nCompPair = len(rootsComp) // 2
    nRealPair = len(rootsReal) // 2

    for i in range(nCompPair):
        root1 = rootsComp[i]
        root2 = rootsComp[i + 1]
        quads = jnp.append(quads, (root1 * root2).real)
        quads = jnp.append(quads, -(root1.real + root2.real))

    for i in range(nRealPair):
        root1 = rootsReal[i]
        root2 = rootsReal[i + 1]
        quads = jnp.append(quads, (root1 * root2).real)
        quads = jnp.append(quads, -(root1.real + root2.real))

    if odd:
        quads = jnp.append(quads, -rootsReal[-1].real)

    return jnp.append(quads, jnp.array(mult_f))


def carma_acvf(arroots: JAXArray, arparam: JAXArray, maparam: JAXArray) -> JAXArray:
    r"""Compute the coefficients of the autocovariance function (ACVF)

    Args:
        arroots: The roots of the autoregressive characteristic polynomial.
        arparam: :math:`\alpha` parameters
        maparam: :math:`\beta` parameters

    Returns:
        ACVF coefficients, each entry corresponds to one root.
    """
    from jax._src import dtypes  # type: ignore

    arparam = jnp.atleast_1d(arparam)
    maparam = jnp.atleast_1d(maparam)

    complex_dtype = dtypes.to_complex_dtype(arparam.dtype)

    p = arparam.shape[0]
    q = maparam.shape[0] - 1
    sigma = maparam[0]

    # normalize beta_0 to 1
    maparam = maparam / sigma

    # init acf product terms
    num_left = jnp.zeros(p, dtype=complex_dtype)
    num_right = jnp.zeros(p, dtype=complex_dtype)
    denom = -2 * arroots.real + jnp.zeros_like(arroots) * 1j

    for k in range(q + 1):
        num_left += maparam[k] * jnp.power(arroots, k)
        num_right += maparam[k] * jnp.power(jnp.negative(arroots), k)

    root_idx = jnp.arange(p)
    for j in range(1, p):
        root_k = arroots[jnp.roll(root_idx, j)]
        denom *= (root_k - arroots) * (jnp.conj(root_k) + arroots)

    return sigma**2 * num_left * num_right / denom


class Integrated(Quasisep):
    r"""A quasiseparable kernel averaged over finite exposure windows

    Many measurements (e.g. any astronomical exposure) are not instantaneous
    samples of the process :math:`f(t)`, but are instead averages over a finite
    integration window:

    .. math::

        y_n = \frac{1}{\delta_n}\int_{t_n - \delta_n/2}^{t_n + \delta_n/2}
            f(t)\,\mathrm{d}t

    This kernel wraps any :class:`Quasisep` kernel describing :math:`f(t)` and
    computes the covariance between these averaged measurements, while
    retaining the quasiseparable structure needed by
    :class:`tinygp.solvers.QuasisepSolver`. The implementation follows the
    augmented state space model from `Rubenzahl, Hattori, et al. (2026)
    <https://arxiv.org/abs/2601.02527>`_ (as implemented in `smolgp
    <https://github.com/smolgp-dev/smolgp>`_): the state of the base process
    :math:`\mathbf{x}` is augmented with integral states :math:`z_k` with
    :math:`\mathrm{d}z_k/\mathrm{d}t = \mathbf{h}\,\mathbf{x}`. The augmented
    state is evaluated at the end of each exposure.

    To support overlapping exposures (e.g. simultaneous observations with
    multiple instruments), the exposures are divided into ``num_lanes``
    "lanes", where the exposures within each lane don't overlap. Each lane has
    its own integral state, which holds the integral over the lane's currently
    open exposure, from its start to the current time, and zero when the lane
    has no open exposure. This means that all of the integrals that appear in
    the calculations are over at most one exposure, so nothing grows with the
    time between exposures. Since the augmented state isn't stationary, this
    kernel implements :func:`Quasisep.state_covariance` to give the prior
    covariance of the augmented state as a function of the open windows. The
    required integrals of the base transition matrix are computed using the
    matrix exponential of an augmented design matrix (Van Loan's method), so
    this works with any base kernel, including sums and products.

    The simplest input coordinates are a tuple ``(t, delta)``, where ``t``
    gives the exposure midpoints and ``delta`` the exposure lengths. A
    ``delta`` of zero is an instantaneous measurement, and passing a plain
    array for the coordinates is equivalent to ``delta = 0``. This is
    sufficient when the exposures don't overlap:

    .. code-block:: python

        kernel = quasisep.Integrated(quasisep.SHO(omega=1.0, quality=5.0))
        gp = GaussianProcess(kernel, (t, texp), diag=yerr**2)
        # Instantaneous predictions use zero length exposures
        mu = gp.predict(y, (t_test, jnp.zeros_like(t_test)))

    For overlapping exposures, each exposure must be assigned to a lane (for
    example, by instrument, or using :func:`Integrated.assign_lanes`) and the
    coordinates should be constructed using :func:`Integrated.coords`, which
    tracks the open exposure in each lane:

    .. code-block:: python

        lane = quasisep.Integrated.assign_lanes(t, texp)
        kernel = quasisep.Integrated(base_kernel, num_lanes=lane.max() + 1)
        order = np.argsort(t + 0.5 * texp)  # sort by the exposure end times
        X = kernel.coords(t[order], texp[order], lane[order])
        gp = GaussianProcess(kernel, X, diag=yerr[order] ** 2)
        mu = gp.predict(y[order], kernel.coords(t_test, jnp.zeros_like(t_test)))

    .. note::

        The inputs must be sorted by the exposure *end* times, ``t + delta /
        2``, and the exposures within each lane must not overlap or touch.
        These conditions are not checked at runtime. Pairwise kernel
        evaluations (``kernel(X1, X2)``) are exact for any exposures.
        Predictions are supported at instantaneous (``delta = 0``) test points
        anywhere, or at finite exposure test points that don't overlap any
        training exposures. Test coordinates should not include lanes.

    .. note::

        Sums and scalar products of ``Integrated`` kernels are pushed into
        the base kernel (e.g. ``2.0 * Integrated(k1) + Integrated(k2)``
        becomes ``Integrated(2.0 * k1 + k2)``), since the integral is linear.
        Other combinations are not supported. This kernel can't be used with
        the :class:`tinygp.solvers.KalmanSolver`.

    Args:
        kernel: The base :class:`Quasisep` kernel describing the instantaneous
            process. Its observation model must not depend on the input
            coordinates.
        num_lanes: The number of lanes of non-overlapping exposures. Defaults
            to 1.
    """

    kernel: Quasisep
    num_lanes: int = eqx.field(static=True, default=1)

    @staticmethod
    def assign_lanes(t: Any, delta: Any) -> np.ndarray:
        """Assign exposures to the minimum number of non-overlapping lanes

        This uses a greedy algorithm on the NumPy arrays of midpoints ``t`` and
        exposure lengths ``delta``, so it can't be used inside of
        ``jax.jit``. The number of lanes is ``lane.max() + 1``.
        """
        t = np.asarray(t)
        delta = np.asarray(delta)
        start = t - 0.5 * delta
        end = t + 0.5 * delta
        lane = np.empty(len(t), dtype=int)
        lane_end: list[float] = []
        for n in np.argsort(start, kind="stable"):
            for k, e in enumerate(lane_end):
                if e < start[n]:
                    lane[n] = k
                    lane_end[k] = end[n]
                    break
            else:
                lane[n] = len(lane_end)
                lane_end.append(end[n])
        return lane

    def coords(
        self, t: JAXArray, delta: JAXArray, lane: JAXArray | None = None
    ) -> tuple[JAXArray, JAXArray, JAXArray, JAXArray]:
        """Build the input coordinates for this kernel

        Args:
            t: The exposure midpoints.
            delta: The exposure lengths.
            lane (optional): The integer lane for each exposure. This should be
                provided for training data with overlapping exposures, and
                omitted for test points.

        Returns:
            A tuple ``(t, delta, lane, starts)``, where ``starts`` has shape
            ``(N, num_lanes)`` and gives the start time of the open exposure in
            each lane at the end of each exposure (or the end time if no
            exposure is open).
        """
        t = jnp.asarray(t)
        delta = jnp.asarray(delta, dtype=jnp.result_type(t))
        start = t - 0.5 * delta
        end = t + 0.5 * delta
        if lane is None:
            lane = jnp.zeros(jnp.shape(t), dtype=int)
            starts = jnp.broadcast_to(start[..., None], t.shape + (self.num_lanes,))
            return t, delta, lane, starts

        lane = jnp.asarray(lane, dtype=int)
        cols = []
        for k in range(self.num_lanes):
            mask = lane == k
            order = jnp.argsort(jnp.where(mask, start, jnp.inf))
            lane_start = jnp.where(mask, start, jnp.inf)[order]
            lane_end = jnp.where(mask, end, -jnp.inf)[order]
            j = jnp.searchsorted(lane_start, end, side="right") - 1
            jj = jnp.clip(j, 0, len(t) - 1)
            is_open = jnp.logical_and(j >= 0, lane_end[jj] >= end)
            col = jnp.where(is_open, lane_start[jj], end)
            # Each exposure is the open exposure in its own lane
            cols.append(jnp.where(mask, start, col))
        return t, delta, lane, jnp.stack(cols, axis=-1)

    def _unpack(self, X: Any) -> tuple[JAXArray, JAXArray, JAXArray, JAXArray]:
        if isinstance(X, (tuple, list)):
            if len(X) == 4:
                t, delta, lane, starts = X
                t = jnp.asarray(t)
                dtype = jnp.result_type(t)
                return (
                    t,
                    jnp.asarray(delta, dtype=dtype),
                    jnp.asarray(lane),
                    jnp.asarray(starts, dtype=dtype),
                )
            if len(X) != 2:
                raise ValueError(
                    "The coordinates for an Integrated kernel must be an array, "
                    "a tuple (t, delta), or the output of Integrated.coords"
                )
            t, delta = X
        else:
            t = X
            delta = jnp.zeros_like(jnp.asarray(X))
        return self.coords(t, delta)

    def coord_to_sortable(self, X: JAXArray) -> JAXArray:
        """Exposures are ordered by their end times"""
        t, delta, _, _ = self._unpack(X)
        return t + 0.5 * delta

    def _base(self) -> tuple[JAXArray, JAXArray, JAXArray]:
        F = ensure_dense(self.kernel.design_matrix())
        Pinf = ensure_dense(self.kernel.stationary_covariance())
        h = self.kernel.observation_model(jnp.zeros(()))
        return F, Pinf, h

    def _phi(self, dt: JAXArray) -> JAXArray:
        """The base transition matrix (in the mean propagation convention)"""
        dt = jnp.asarray(dt)
        return ensure_dense(self.kernel.transition_matrix(jnp.zeros_like(dt), dt)).T

    def _integrated_phi(self, dt: JAXArray) -> tuple[JAXArray, JAXArray]:
        r"""The first and second integrals of the transition matrix

        These are :math:`\int_0^\tau \Phi(s)\,\mathrm{d}s` and
        :math:`\int_0^\tau\int_0^u \Phi(s)\,\mathrm{d}s\,\mathrm{d}u`, computed
        from the matrix exponential of an augmented design matrix.
        """
        F = ensure_dense(self.kernel.design_matrix())
        d = F.shape[0]
        eye = jnp.eye(d, dtype=F.dtype)
        zero = jnp.zeros_like(eye)
        M = jnp.block([[F, eye, zero], [zero, zero, eye], [zero, zero, zero]])
        E = jax.scipy.linalg.expm(M * dt)
        return E[:d, d : 2 * d], E[:d, 2 * d :]

    def _kernel_integrals(self, tau: JAXArray) -> tuple[JAXArray, JAXArray]:
        r"""The first and second integrals of the base kernel from 0 to ``|tau|``

        Returns :math:`G'(\tau)` and :math:`G(\tau)`, where :math:`G` is the
        even function with :math:`G'' = k` and :math:`G(0) = G'(0) = 0`.
        """
        _, Pinf, h = self._base()
        Phi1, Phi2 = self._integrated_phi(jnp.abs(tau))
        Ph = Pinf @ h
        return jnp.sign(tau) * (h @ Phi1 @ Ph), h @ Phi2 @ Ph

    def _left(self, delta: JAXArray) -> JAXArray:
        """The vector ``r`` where ``y = r @ x(start) + (independent noise)``"""
        _, _, h = self._base()
        Phi1, _ = self._integrated_phi(delta)
        return jnp.where(delta > 0, h @ Phi1 / _safe(delta), h)

    def _right(self, delta: JAXArray) -> JAXArray:
        """The cross covariance between the base state at the end and ``y``"""
        _, Pinf, h = self._base()
        Phi1, _ = self._integrated_phi(delta)
        return jnp.where(delta > 0, Phi1 @ Pinf @ h / _safe(delta), Pinf @ h)

    def _open_windows(self, X: JAXArray) -> tuple[JAXArray, JAXArray, JAXArray]:
        """The end time, and the start times and lengths of the open windows"""
        t, delta, _, starts = self._unpack(X)
        end = t + 0.5 * delta
        return end, starts, jnp.maximum(end - starts, 0)

    def state_covariance(self, X: JAXArray) -> JAXArray:
        """The prior covariance of the augmented state at the end of an exposure"""
        _, Pinf, h = self._base()
        _, _, u = self._open_windows(X)
        Ph = Pinf @ h
        Phi1, Phi2 = jax.vmap(self._integrated_phi)(u)

        # The covariance between the base state and each integral state
        C = Phi1 @ Ph

        # The covariance between the integrals over two windows that both end
        # now: split the longer window into the overlapping part and an
        # adjacent earlier part to avoid any cancellations
        G = Phi2 @ Ph @ h
        is_j = u[:, None] <= u[None, :]
        Phi1_short = jnp.where(is_j[:, :, None, None], Phi1[:, None], Phi1[None, :])
        G_short = jnp.where(is_j, G[:, None], G[None, :])
        Phi1_diff, _ = jax.vmap(jax.vmap(self._integrated_phi))(
            jnp.abs(u[:, None] - u[None, :])
        )
        V = 2 * G_short + jnp.einsum("i,jkil,jklm,m->jk", h, Phi1_short, Phi1_diff, Ph)
        return jnp.block([[Pinf, C.T], [C, V]])

    def design_matrix(self) -> JAXArray:
        F, _, h = self._base()
        d = F.shape[0]
        K = self.num_lanes
        return jnp.block(
            [
                [F, jnp.zeros((d, K))],
                [jnp.tile(h[None, :], (K, 1)), jnp.zeros((K, K))],
            ]
        )

    def stationary_covariance(self) -> JAXArray:
        """The augmented state covariance with no open exposures

        The augmented process is not stationary because the integral states
        are reset, so see :func:`state_covariance` for the coordinate-dependent
        version used in the calculations.
        """
        return self.state_covariance(jnp.zeros(()))

    def observation_model(self, X: JAXArray) -> JAXArray:
        _, delta, lane, _ = self._unpack(X)
        _, _, h = self._base()
        h_inst = jnp.concatenate([h, jnp.zeros(self.num_lanes, dtype=h.dtype)])
        h_int = jnp.zeros_like(h_inst).at[h.shape[0] + lane].set(1 / _safe(delta))
        return jnp.where(delta > 0, h_int, h_inst)

    def transition_matrix(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        _, _, h = self._base()
        end1, _, _ = self._open_windows(X1)
        end2, starts2, u2 = self._open_windows(X2)

        # The base state evolves freely. All time differences are clipped at
        # zero to avoid overflow for invalid inputs.
        dt = jnp.maximum(end2 - end1, 0)
        Phi = self._phi(dt)

        # Each lane with an open exposure at X2 either continues integrating
        # from X1 or starts integrating at its start time; other lanes are zero
        restart = starts2 > end1
        is_open = u2 > 0
        Phi1_u, _ = jax.vmap(self._integrated_phi)(u2)
        Phi_gap = jax.vmap(self._phi)(jnp.maximum(starts2 - end1, 0))
        row_restart = jnp.einsum("i,kij,kjl->kl", h, Phi1_u, Phi_gap)
        row_continue = h @ self._integrated_phi(dt)[0]
        rows = jnp.where(restart[:, None], row_restart, row_continue[None, :])
        rows = jnp.where(is_open[:, None], rows, 0)
        keep = jnp.diag(jnp.logical_and(is_open, ~restart).astype(Phi.dtype))

        d = Phi.shape[0]
        A = jnp.block([[Phi, jnp.zeros((d, self.num_lanes))], [rows, keep]])
        return A.T

    def _window_covariance(
        self, start: JAXArray, end: JAXArray, t: JAXArray, delta: JAXArray
    ) -> JAXArray:
        """The covariance between the integral of f over a window and data

        The window is split into the parts before, during, and after the data
        exposure, so that only the overlapping part uses the double integral of
        the kernel, and the arguments are bounded by the exposure lengths.
        """
        _, Pinf, h = self._base()
        Ph = Pinf @ h
        a = t - 0.5 * delta
        b = t + 0.5 * delta

        # Before the exposure
        p = jnp.minimum(end, a)
        L1 = jnp.maximum(p - start, 0)
        before = (
            self._left(delta)
            @ self._phi(jnp.maximum(a - p, 0))
            @ self._integrated_phi(L1)[0]
            @ Ph
        )

        # During the exposure
        m1 = jnp.clip(start, a, b)
        m2 = jnp.clip(end, a, b)
        taus = jnp.stack([m2 - a, m2 - b, m1 - a, m1 - b])
        _, G = jax.vmap(self._kernel_integrals)(taus)
        during = (G[0] - G[1] - G[2] + G[3]) / _safe(delta)
        during = jnp.where(jnp.logical_and(delta > 0, m2 > m1), during, 0)

        # After the exposure
        q = jnp.maximum(start, b)
        L3 = jnp.maximum(end - q, 0)
        after = (
            h
            @ self._integrated_phi(L3)[0]
            @ self._phi(jnp.maximum(q - b, 0))
            @ self._right(delta)
        )

        return before + during + after

    def state_observation_covariance(self, X_state: JAXArray, X: JAXArray) -> JAXArray:
        """The covariance between the augmented state at ``X_state`` and data at ``X``

        The default implementation would propagate the augmented state forward
        from the end of the exposure ``X``, but that misses the correlation when
        ``X`` overlaps an open exposure at ``X_state`` (for example, an
        instantaneous prediction during an exposure), so we compute the
        covariance with the integral states explicitly.
        """
        end, starts, _ = self._open_windows(X_state)
        t, delta, _, _ = self._unpack(X)
        dt = jnp.maximum(end - (t + 0.5 * delta), 0)
        cx = self._phi(dt) @ self._right(delta)
        cz = jax.vmap(lambda s: self._window_covariance(s, end, t, delta))(starts)
        return jnp.concatenate([cx, cz])

    def evaluate(self, X1: JAXArray, X2: JAXArray) -> JAXArray:
        """The exact covariance between two (possibly overlapping) exposures"""
        t1, delta1, _, _ = self._unpack(X1)
        t2, delta2, _, _ = self._unpack(X2)

        # Order the exposures by their end times; the kernel is symmetric
        swap = t2 + 0.5 * delta2 < t1 + 0.5 * delta1
        t1, t2 = jnp.where(swap, t2, t1), jnp.where(swap, t1, t2)
        delta1, delta2 = jnp.where(swap, delta2, delta1), jnp.where(
            swap, delta1, delta2
        )
        start1, end1 = t1 - 0.5 * delta1, t1 + 0.5 * delta1
        start2, end2 = t2 - 0.5 * delta2, t2 + 0.5 * delta2
        gap = start2 - end1

        # When the exposures don't overlap, the state space representation gives
        # a numerically stable expression
        separate = (
            self._left(delta2) @ self._phi(jnp.maximum(gap, 0)) @ self._right(delta1)
        )

        # Otherwise, we use the double integral of the base kernel:
        #   int_a1^b1 int_a2^b2 k(s - s') ds' ds
        #       = G(b1 - a2) - G(b1 - b2) - G(a1 - a2) + G(a1 - b2)
        # and its limits when one of the exposures is instantaneous.
        # The arguments are zeroed for separated exposures, to keep them bounded
        # by the exposure lengths and avoid NaN gradients from the unused branch
        taus = jnp.stack([end1 - start2, end1 - end2, start1 - start2, start1 - end2])
        taus = jnp.where(gap >= 0, 0, taus)
        dG, G = jax.vmap(self._kernel_integrals)(taus)
        both = (G[0] - G[1] - G[2] + G[3]) / _safe(delta1 * delta2)
        only2 = (dG[2] - dG[3]) / _safe(delta2)  # t1 == start1 == end1
        only1 = (dG[0] - dG[2]) / _safe(delta1)  # t2 == start2 == end2
        overlap = jnp.where(
            delta1 > 0,
            jnp.where(delta2 > 0, both, only1),
            jnp.where(delta2 > 0, only2, 0),
        )

        return jnp.where(gap >= 0, separate, overlap)

    def __add__(self, other: Kernel | JAXArray) -> Kernel:
        if not isinstance(other, Integrated):
            raise ValueError(
                "Integrated kernels can only be added to other Integrated kernels"
            )
        if other.num_lanes != self.num_lanes:
            raise ValueError("Integrated kernels must have the same number of lanes")
        return Integrated(self.kernel + other.kernel, num_lanes=self.num_lanes)

    def __radd__(self, other: Any) -> Kernel:
        if other == 0:
            return self
        return self.__add__(other)

    def __mul__(self, other: Kernel | JAXArray) -> Kernel:
        if isinstance(other, Kernel) or jnp.ndim(other) != 0:
            raise ValueError("Integrated kernels can only be multiplied by scalars")
        return Integrated(other * self.kernel, num_lanes=self.num_lanes)

    def __rmul__(self, other: Any) -> Kernel:
        return self.__mul__(other)


def _safe(x: JAXArray) -> JAXArray:
    """Replace zeros with ones to avoid NaNs in unused branches of jnp.where"""
    return jnp.where(x == 0, 1, x)
