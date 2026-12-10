"""Algorithm 1 of the paper and the four methods it is compared with.

Every method yields its iterates, starting with x_1. The second component of the output is True if the
Barzilai-Borwein estimate B_n is the smallest term of the stepsize rule (Algorithm 1 only).

All methods use alpha_n = 1/(n+1), eps_n = eps/(n+1)^2 and, if the stepsize may increase, xi_n = 1/(n+1)^xi.
The default values of the parameters are those of Table 1.
"""
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm

from bilevel_vi.core import CountedOperator, Problem

Iterates = Iterator[tuple[np.ndarray, bool]]


def project_halfspace(v: np.ndarray, h: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Projection of v onto {u : <h, u - y> <= 0}."""
    hh = h @ h
    return v - max(h @ (v - y), 0.0) / hh * h if hh > 0 else v


def inertial_point(n: int, x: np.ndarray, x_prev: np.ndarray, theta: float, eps: float) -> np.ndarray:
    """w_n = x_n + theta_n (x_n - x_{n-1}) with theta_n = min{theta, eps_n / ||x_n - x_{n-1}||}."""
    step = x - x_prev
    size = norm(step)
    theta_n = theta if size == 0 else min(theta, eps / (n + 1.0) ** 2 / size)
    return x + theta_n * step


def steepest_descent(n: int, z: np.ndarray, problem: Problem, gamma: float) -> np.ndarray:
    """x_{n+1} = z_n - alpha_n gamma F z_n."""
    return z - 1.0 / (n + 1.0) * gamma * problem.F(z)


def norm_ratio(mu, w, y, Mw, My) -> float:
    """mu ||w - y|| / ||Mw - My||, or infinity if Mw = My."""
    size = norm(Mw - My)
    return mu * norm(w - y) / size if size > 0 else np.inf


def inner_product_ratio(mu, w, y, z, Mw, My) -> float:
    """mu (||w - y||^2 + ||z - y||^2) / (2 <Mw - My, z - y>), or infinity if the inner product is not positive."""
    inner = (Mw - My) @ (z - y)
    return mu * (norm(w - y) ** 2 + norm(z - y) ** 2) / (2.0 * inner) if inner > 0 else np.inf


# ---------------------------------------------------------------------------------------------- Algorithm 1
@dataclass(frozen=True)
class Algorithm1:
    gamma: float = 1.0
    mu: float = 0.7
    d: float = 0.5
    phi: float = 1.15
    chi1: float = 1.0
    theta: float = 0.8
    eps: float = 100.0
    xi: float = 1.1
    rule: str = "paper"  # "TLC": the stepsize rule of Tan, Li and Cho, used in Section 6.1 only


def algorithm1(problem: Problem, M: CountedOperator, x1: np.ndarray, p: Algorithm1) -> Iterates:
    """The proposed method, with chi_{n+1} = min{chi_n + xi_n, R_n, B_n}."""
    if not (0 < p.d < p.mu < 1 and 0 < p.phi < 2 / (1 + p.mu)):
        raise ValueError("need 0 < d < mu < 1 and 0 < phi < 2/(1 + mu)")
    x_prev, x, chi = problem.x0, x1, p.chi1
    w_prev = Mw_prev = None
    yield x, False
    n = 0
    while True:
        n += 1
        w = inertial_point(n, x, x_prev, p.theta, p.eps)
        Mw = M(w)
        y = problem.project(w - chi * Mw)
        My = M(y)
        z = project_halfspace(w - p.phi * chi * My, w - chi * Mw - y, y)
        x_prev, x = x, steepest_descent(n, z, problem, p.gamma)

        B = np.inf
        if p.rule == "TLC":
            R = inner_product_ratio(p.mu, w, y, z, Mw, My)
        else:
            R = norm_ratio(p.mu, w, y, Mw, My)
            if w_prev is not None:
                s, q = w - w_prev, Mw - Mw_prev
                B = p.d * (s @ s) / (s @ q) if s @ q > 0 else np.inf
        increased = chi + 1.0 / (n + 1.0) ** p.xi
        chi = min(increased, R, B)
        w_prev, Mw_prev = w, Mw
        yield x, bool(B < min(increased, R))


# ------------------------------------------------------------------------ Tan, Liu and Qin, Algorithm 3.1
@dataclass(frozen=True)
class TLQ:
    """doi:10.1007/s13160-020-00450-y; the values are those of Example 4.1 there."""
    gamma: float = 1.7
    mu: float = 0.1
    chi1: float = 0.6
    theta: float = 0.4
    eps: float = 100.0


def tlq(problem: Problem, M: CountedOperator, x1: np.ndarray, p: TLQ) -> Iterates:
    x_prev, x, chi = problem.x0, x1, p.chi1
    yield x, False
    n = 0
    while True:
        n += 1
        w = inertial_point(n, x, x_prev, p.theta, p.eps)
        Mw = M(w)
        y = problem.project(w - chi * Mw)
        My = M(y)
        z = project_halfspace(w - chi * My, w - chi * Mw - y, y)
        x_prev, x = x, steepest_descent(n, z, problem, p.gamma)
        chi = min(chi, inner_product_ratio(p.mu, w, y, z, Mw, My))
        yield x, False


# ------------------------------------------------------------------------- Tan, Li and Cho, Algorithm 3.1
@dataclass(frozen=True)
class TLC:
    """doi:10.23952/jano.4.2022.3.08; the values are those of Example 4.1 there."""
    gamma: float = 1.7
    mu: float = 0.1
    relaxation: float = 1.5
    chi1: float = 1.0
    theta: float = 0.3
    eps: float = 100.0
    xi: float = 1.1


def tlc(problem: Problem, M: CountedOperator, x1: np.ndarray, p: TLC) -> Iterates:
    x_prev, x, chi = problem.x0, x1, p.chi1
    yield x, False
    n = 0
    while True:
        n += 1
        w = inertial_point(n, x, x_prev, p.theta, p.eps)
        Mw = M(w)
        y = problem.project(w - chi * Mw)
        My = M(y)
        z = project_halfspace(w - p.relaxation * chi * My, w - chi * Mw - y, y)
        x_prev, x = x, steepest_descent(n, z, problem, p.gamma)
        chi = min(chi + 1.0 / (n + 1.0) ** p.xi, inner_product_ratio(p.mu, w, y, z, Mw, My))
        yield x, False


# ------------------------------------------------------------------------------ Tan and Cho, Algorithm 2.1
@dataclass(frozen=True)
class TC:
    """doi:10.1016/j.cnsns.2021.106160; the values are those of Example 3.2 there."""
    gamma: float = 1.7
    mu: float = 0.1
    delta: float = 1.5
    tau: float = 0.8
    chi1: float = 0.5
    theta: float = 0.4
    eps: float = 1.0
    xi: float = 1.1


def tc(problem: Problem, M: CountedOperator, x1: np.ndarray, p: TC) -> Iterates:
    x_prev, x, chi = problem.x0, x1, p.chi1
    yield x, False
    n = 0
    while True:
        n += 1
        w = inertial_point(n, x, x_prev, p.theta, p.eps)
        Mw = M(w)
        y = problem.project(w - p.tau * chi * Mw)
        My = M(y)
        c = w - y - p.tau * chi * (Mw - My)
        cc = c @ c
        factor = (w - y) @ c / cc if cc > 0 else 0.0
        z = project_halfspace(w - p.delta * chi * factor * My, w - p.tau * chi * Mw - y, y)
        x_prev, x = x, steepest_descent(n, z, problem, p.gamma)
        chi = min(chi + 1.0 / (n + 1.0) ** p.xi, norm_ratio(p.mu, w, y, Mw, My))
        yield x, False


# ------------------------------------------------------------ Qin, Petrusel, Tan and Yao, Algorithm 3.1
@dataclass(frozen=True)
class QPTY:
    """doi:10.24193/fpt-ro.2024.1.19; the values are those of Example 4.1 there."""
    gamma: float = 1.7
    mu: float = 0.1
    delta: float = 2.0
    ell: float = 0.5
    theta: float = 0.4
    eps: float = 100.0
    max_trials: int = 60


def qpty(problem: Problem, M: CountedOperator, x1: np.ndarray, p: QPTY) -> Iterates:
    x_prev, x = problem.x0, x1
    yield x, False
    n = 0
    while True:
        n += 1
        w = inertial_point(n, x, x_prev, p.theta, p.eps)
        z = _line_search(problem, M, w, M(w), p)
        x_prev, x = x, steepest_descent(n, z, problem, p.gamma)
        yield x, False


def _line_search(problem: Problem, M: CountedOperator, w: np.ndarray, Mw: np.ndarray, p: QPTY) -> np.ndarray:
    for m in range(p.max_trials):
        chi = p.delta * p.ell**m
        y = problem.project(w - chi * Mw)
        My = M(y)
        z = project_halfspace(w - chi * My, w - chi * Mw - y, y)
        if chi * (My - Mw) @ (y - z) <= 0.5 * p.mu * (norm(w - y) ** 2 + norm(y - z) ** 2):
            return z
    raise RuntimeError("the line search failed")


METHODS = {
    "Algorithm 1": (algorithm1, Algorithm1()),
    "TLQ": (tlq, TLQ()),
    "TLC": (tlc, TLC()),
    "TC": (tc, TC()),
    "QPTY": (qpty, QPTY()),
}
