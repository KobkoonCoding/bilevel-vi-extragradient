"""Run with: python -m pytest"""
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bilevel_vi.core import run  # noqa: E402
from bilevel_vi.examples import EXAMPLES  # noqa: E402
from bilevel_vi.methods import METHODS, Algorithm1, algorithm1  # noqa: E402
from bilevel_vi.speech import RANDOM_LOSS, TESTS, channel, make_problem, paper_problems, recordings_of  # noqa: E402


@pytest.mark.parametrize("example", EXAMPLES)
def test_known_solution_solves_both_levels(example):
    problem = EXAMPLES[example](200, 0)
    p = problem.solution
    assert np.linalg.norm(p - problem.project(p - problem.M(p))) < 1e-12
    assert problem.F(p) @ (problem.project(p - problem.F(p)) - p) <= 0


@pytest.mark.parametrize("example", EXAMPLES)
def test_lower_level_operator_is_pseudomonotone(example):
    problem = EXAMPLES[example](200, 1)
    rng = np.random.default_rng(0)
    for _ in range(500):
        x, y = rng.normal(scale=3, size=(2, 200))
        if problem.M(x) @ (y - x) >= 0:
            assert problem.M(y) @ (y - x) >= -1e-9


@pytest.mark.parametrize("name", METHODS)
def test_methods_converge_and_respect_the_budget(name):
    method, parameters = METHODS[name]
    history = run(method, EXAMPLES["6.2"](40, 0), parameters, 2000, 0.1)
    assert history.evaluations[-1] <= 2000
    assert history.errors[-1] < 0.1 * history.errors[0]


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        next(algorithm1(EXAMPLES["6.1"](40, 0), None, np.zeros(40), Algorithm1(mu=0.7, d=0.8)))


@pytest.mark.parametrize("test", TESTS)
def test_clean_speech_is_feasible(test):
    speech = make_problem(recordings_of(test)[0], test)
    z = channel(speech.clean.size) @ speech.clean
    assert np.all(z >= speech.lower - 1e-9) and np.all(z <= speech.upper + 1e-9)
    assert np.linalg.norm(speech.problem.M(speech.problem.solution)) < 1e-8


@pytest.mark.parametrize("test", RANDOM_LOSS)
def test_random_loss_loses_the_given_share(test):
    speech = make_problem(recordings_of(test)[1], test)
    assert speech.corrupted.mean() == pytest.approx(RANDOM_LOSS[test], abs=1e-4)
    assert np.all(speech.observed[speech.corrupted] == 0)


def test_stored_results_of_one_recording():
    stored = pd.read_csv(ROOT / "results" / "speech.csv", dtype={"speaker": str})
    test, recording = paper_problems()[0]
    problem = make_problem(recording, test).problem
    level = 1e-2 * np.linalg.norm(problem.solution)
    for name, (method, parameters) in METHODS.items():
        row = stored[(stored.test == test) & (stored.speaker == recording.speaker) & (stored.method == name)].iloc[0]
        history = run(method, problem, parameters, 20000, 1e-3, stop_at=level)
        assert history.evaluations_to(level) == pytest.approx(row["evaluations_0.01"], rel=0.02)  # rounding
