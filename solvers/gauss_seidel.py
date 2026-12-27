"""Gauss-Seidel uses the latest coordinate updates during each sweep."""
from .linear import shifted_step, solve_system


class GaussSeidel:
    """Gauss-Seidel iterative solver for neural-network optimisation.

    Parameters
    ----------
    lr : float, default 0.01
        Learning rate applied to the solved update direction.
    max_inner_iters : int, default 10
        Maximum number of Gauss-Seidel sweeps per outer step.
    tolerance : float, default 1e-6
        Early-stop tolerance on the ||Deltax|| / ||x|| relative change.
    """

    def __init__(self, lr=0.01, max_inner_iters=10, tolerance=1e-6, regularization=0.1):
        self.lr = lr
        self.max_inner_iters = max_inner_iters
        self.tolerance = tolerance
        self.regularization = regularization
        self.name = 'Gauss-Seidel'

    def step(self, network, X, y):
        """Update the network and return the training loss before the step."""
        return shifted_step(self, network, X, y, "gauss_seidel",
                            max_inner_iters=self.max_inner_iters, tolerance=self.tolerance)

    def _gauss_seidel_solve(self, A, b):
        """Keep the direct diagnostic entry point for the original audit."""
        delta, self.diagnostics = solve_system(A, b, "gauss_seidel",
                                               max_inner_iters=self.max_inner_iters,
                                               tolerance=self.tolerance)
        return delta

    def __repr__(self):
        return (
            f"GaussSeidel(lr={self.lr}, max_inner_iters={self.max_inner_iters}, "
            f"tolerance={self.tolerance})"
        )
