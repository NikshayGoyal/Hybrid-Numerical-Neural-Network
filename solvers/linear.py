"""Diagnostics for the small, dense, shifted Hessian systems in this study."""
import numpy as np


def solve_system(A, b, method, *, max_inner_iters=20, tolerance=1e-6):
    """Return direction and diagnostics. A small iterate change need not mean convergence.

    Keep the original stopping rule for the historical experiment, but always
    measure the final relative residual and flag missed tolerances explicitly.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if b.ndim != 1 or not b.size or A.shape != (len(b), len(b)):
        raise ValueError("Expected a square matrix and matching nonempty vector")
    if not (np.isfinite(A).all() and np.isfinite(b).all()):
        raise FloatingPointError("Nonfinite system")
    if max_inner_iters < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid iteration limit or tolerance")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        if method == "direct":
            x = np.linalg.solve(A, b)
            sweeps, stop = 1, "direct"
        elif method in ("jacobi", "gauss_seidel"):
            diag = np.diag(A)
            if np.any(np.abs(diag) < 1e-12):
                raise np.linalg.LinAlgError("Zero or near-zero diagonal")
            x = np.zeros_like(b)
            stop = "limit"
            for sweeps in range(1, max_inner_iters + 1):
                old = x.copy()
                if method == "jacobi":
                    x = (b - A @ old + diag * old) / diag
                else:
                    for i in range(len(b)):
                        rem = b[i] - np.dot(A[i, :], x) + diag[i] * x[i]
                        x[i] = rem / diag[i]
                if np.linalg.norm(x - old) / (np.linalg.norm(x) + 1e-12) < tolerance:
                    stop = "change"
                    break
        else:
            raise ValueError(f"Unknown linear solver {method}")
        rhs = np.linalg.norm(b)
        residual = np.linalg.norm(A @ x - b) / (rhs if rhs else 1.0)
        dot = x @ b
        if not np.all(np.isfinite([rhs, residual, dot])) or not np.all(np.isfinite(x)):
            raise FloatingPointError("Nonfinite solve diagnostics")
    return x, dict(inner_iters=sweeps, inner_stop=stop, residual=float(residual),
                   residual_ok=bool(residual <= tolerance), grad_dot_direction=float(dot))


def shifted_step(solver, network, X, y, method, **options):
    """Apply the legacy update without silently changing the named solver."""
    if network.num_params() > 2000:
        raise ValueError("Dense Hessian limited to 2,000 parameters. Use a smaller model.")
    solver.diagnostics = {}
    loss = network.backward(X, y)
    g = network.get_flat_grads()
    H = network.compute_hessian(X, y)
    A = H + solver.regularization * np.eye(g.size)
    direction, solver.diagnostics = solve_system(A, g, method, **options)
    if not solver.diagnostics["residual_ok"]:
        raise np.linalg.LinAlgError(
            f"{method} failed to meet the residual tolerance "
            f"after {solver.diagnostics['inner_iters']} iterations "
            f"(relative residual {solver.diagnostics['residual']:.6g})"
        )
    candidate = network.get_flat_params() - solver.lr * direction
    if not np.isfinite(candidate).all():
        raise FloatingPointError("Nonfinite update")
    network.set_flat_params(candidate)
    return loss
