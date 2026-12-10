"""Examples 6.1 and 6.2: M(x) = h(x) M_0(x) with h(x) = (1 + ||x - x_c|| / sqrt(m))^(-3), C = [-2, 2]^m, F(x) = x - a."""
import numpy as np

from bilevel_vi.core import Operator, Problem

BOUND = 2.0


def _project(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -BOUND, BOUND)


def _problem(M0: Operator, x_c: np.ndarray, a: np.ndarray, x0: np.ndarray, solution: np.ndarray) -> Problem:
    root_m = np.sqrt(x_c.size)

    def M(x: np.ndarray) -> np.ndarray:
        return (1.0 + np.linalg.norm(x - x_c) / root_m) ** -3 * M0(x)

    return Problem(M=M, F=lambda x: x - a, project=_project, x0=x0, solution=solution)


def example_diagonal(m: int, seed: int) -> Problem:
    """Example 6.1: M_0 x = Lambda (x - x_hat), and a quarter of the diagonal entries of Lambda are zero."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(m)
    zero, outside = order[: m // 4], order[m // 4: m // 2]
    lam = np.logspace(np.log10(0.5), np.log10(8.0), m)
    rng.shuffle(lam)
    lam[zero] = 0.0
    centre = rng.uniform(-1.5, 1.5, m)
    sign = np.where(centre >= 0, 1.0, -1.0)
    shift = np.zeros(m)  # moves x_hat to +3 or -3, outside of C, on a quarter of the coordinates
    shift[outside] = -lam[outside] * sign[outside] * (3.0 - np.abs(centre[outside]))
    x_c = rng.uniform(-2.0, 2.0, m)
    a = rng.uniform(-2.5, 2.5, m)
    x0 = _project(rng.uniform(-3, 3, m))
    x_hat = centre - shift / np.where(lam > 0, lam, 1.0)
    solution = np.where(lam > 0, _project(x_hat), _project(a))
    return _problem(lambda x: lam * (x - centre) + shift, x_c, a, x0, solution)


def example_rotation(m: int, seed: int) -> Problem:
    """Example 6.2: M_0 acts as a rotation plus a small multiple of the identity on 3m/8 pairs of coordinates."""
    if m % 8:
        raise ValueError("m must be a multiple of 8")
    rng = np.random.default_rng(seed)
    pairs = 3 * m // 8
    order = rng.permutation(m)
    i, j, free = order[:pairs], order[pairs: 2 * pairs], order[2 * pairs:]
    omega = np.logspace(np.log10(0.5), np.log10(5.0), pairs)
    rng.shuffle(omega)
    rho = 0.1 * omega
    x_hat = np.zeros(m)
    paired = np.concatenate([i, j])
    x_hat[paired] = rng.uniform(-1.5, 1.5, paired.size)
    x_c = rng.uniform(-2.0, 2.0, m)
    a = rng.uniform(-2.5, 2.5, m)
    x0 = _project(rng.uniform(-3, 3, m))
    solution = x_hat.copy()
    solution[free] = _project(a)[free]
    root_m = np.sqrt(m)

    def M(x: np.ndarray) -> np.ndarray:
        u, v = x[i] - x_hat[i], x[j] - x_hat[j]
        h = (1.0 + np.linalg.norm(x - x_c) / root_m) ** -3
        out = np.zeros(m)
        out[i] = h * (rho * u - omega * v)
        out[j] = h * (omega * u + rho * v)
        return out

    return Problem(M=M, F=lambda x: x - a, project=_project, x0=x0, solution=solution)


EXAMPLES = {"6.1": example_diagonal, "6.2": example_rotation}
