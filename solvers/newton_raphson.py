"""Fixed-shift Newton variants. Both use a direct solve with explicit failures."""
from .linear import shifted_step


class _NewtonBase:
    def _newton_step(self, network, X, y):
        return shifted_step(self, network, X, y, "direct")


class NewtonRaphson(_NewtonBase):
    """Full Newton-Raphson optimiser.

    Uses `lr = 1.0` by default, giving the classic quadratic-convergence
    Newton step.  A small Tikhonov term is added to the Hessian for
    numerical safety.

    Parameters
    ----------
    lr : float, default 1.0
        Step-size multiplier (1.0 = pure Newton).
    regularization : float, default 1e-4
        Coefficient lambda for Tikhonov regularisation of the Hessian.
    """

    def __init__(self, lr=1.0, regularization=1e-4):
        self.lr = lr
        self.regularization = regularization
        self.name = 'Newton-Raphson'

    def step(self, network, X, y):
        """One Newton-Raphson parameter update.

        Parameters
        ----------
        network : NeuralNetwork
        X : ndarray  - input batch
        y : ndarray  - targets

        Returns
        -------
        loss : float
            Loss value **before** the update.
        """
        return self._newton_step(network, X, y)

    def __repr__(self):
        return (
            f"NewtonRaphson(lr={self.lr}, "
            f"regularization={self.regularization})"
        )


# ======================================================================
# Damped Newton
# ======================================================================

class DampedNewton(_NewtonBase):
    """Damped Newton optimiser.

    Identical to :class:`NewtonRaphson` except the default step size is
    smaller (``lr = 0.1``), which can reduce overshoot but does not
    guarantee descent on non-convex losses.

    Parameters
    ----------
    lr : float, default 0.1
        Damping factor (typically 0.1-0.5).
    regularization : float, default 1e-4
        Coefficient lambda for Tikhonov regularisation of the Hessian.
    """

    def __init__(self, lr=0.1, regularization=1e-4):
        self.lr = lr
        self.regularization = regularization
        self.name = 'Damped Newton'

    def step(self, network, X, y):
        """One damped-Newton parameter update.

        Parameters
        ----------
        network : NeuralNetwork
        X : ndarray  - input batch
        y : ndarray  - targets

        Returns
        -------
        loss : float
            Loss value **before** the update.
        """
        return self._newton_step(network, X, y)

    def __repr__(self):
        return (
            f"DampedNewton(lr={self.lr}, "
            f"regularization={self.regularization})"
        )
