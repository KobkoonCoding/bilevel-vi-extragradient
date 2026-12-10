"""Bilevel variational inequalities and the loop that runs a method on them.

The lower-level problem is to find u in C with <Mu, v - u> >= 0 for all v in C, and S is its solution set.
The bilevel problem is to find p in S with <Fp, v - p> >= 0 for all v in S.
"""
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

Operator = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, eq=False)
class Problem:
    M: Operator            # lower-level operator
    F: Operator            # upper-level operator, with beta = L_F = 1 in all test problems
    project: Operator      # projection onto C
    x0: np.ndarray         # starting point
    solution: np.ndarray   # solution p of the bilevel problem


class BudgetExhausted(Exception):
    """Raised by the evaluation of M that would exceed the budget."""


class CountedOperator:
    """The operator M together with the number of its evaluations."""

    def __init__(self, operator: Operator, budget: int) -> None:
        self.operator = operator
        self.budget = budget
        self.calls = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.calls >= self.budget:
            raise BudgetExhausted
        self.calls += 1
        return self.operator(x)


@dataclass(frozen=True, eq=False)
class History:
    evaluations: np.ndarray  # evaluations of M made when each iterate is ready
    errors: np.ndarray       # ||x_n - p||
    x: np.ndarray            # last iterate
    bb_share: float          # share of the iterations in which B_n is the smallest term of the stepsize rule

    def evaluations_to(self, level: float) -> float:
        """Evaluations of M until the error is at most `level`, or nan if this does not happen."""
        hits = np.flatnonzero(self.errors <= level)
        return float(self.evaluations[hits[0]]) if hits.size else float("nan")

    def on_grid(self, grid: np.ndarray) -> np.ndarray:
        """Error of the last iterate that is ready after each number of evaluations in `grid`."""
        index = np.searchsorted(self.evaluations, grid, side="right") - 1
        return self.errors[np.maximum(index, 0)]


Method = Callable[[Problem, CountedOperator, np.ndarray, Any], Iterator[tuple[np.ndarray, bool]]]


def run(method: Method, problem: Problem, parameters: Any, budget: int, start_noise: float, seed: int = 0,
        stop_at: float = 0.0) -> History:
    """Run a method until `budget` evaluations of M are used or the error is at most `stop_at`.

    The second starting point is x_1 = x_0 + start_noise * N(0, I). It is the same for all methods.
    """
    M = CountedOperator(problem.M, budget)
    x1 = problem.x0 + start_noise * np.random.default_rng(seed).normal(size=problem.x0.size)
    evaluations, errors, bb_count, x = [], [], 0, x1
    try:
        for x, bb_active in method(problem, M, x1, parameters):
            evaluations.append(M.calls)
            errors.append(float(np.linalg.norm(x - problem.solution)))
            bb_count += bb_active
            if errors[-1] <= stop_at:
                break
    except BudgetExhausted:
        pass
    iterations = len(errors) - 1
    return History(np.array(evaluations), np.array(errors), x, bb_count / max(iterations, 1))
