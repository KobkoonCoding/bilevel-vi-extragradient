"""Run the experiments of Section 6 and store their results in results/.

Usage: python scripts/run_experiments.py PART [--workers N]

PART        content                                                          paper
selection   28 parameter combinations of Algorithm 1 on tuning instances     Section 6.1
examples    Examples 6.1 and 6.2                                             Table 2, Figure 1
speech      the four shown recordings                                        Tables 3 and 4, Figures 2 and 3
recordings  all 36 recordings in both tests                                  Section 6.3
ablation    Algorithm 1 with the stepsize rule of TLC                        Section 6.1
all         everything above
"""
import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))

from bilevel_vi.core import History, run  # noqa: E402
from bilevel_vi.examples import EXAMPLES  # noqa: E402
from bilevel_vi.methods import METHODS, Algorithm1, algorithm1  # noqa: E402
from bilevel_vi.speech import Recording, load_recordings, make_problem, shown_recordings, snr  # noqa: E402

RESULTS = ROOT / "results"
SIZES, SEEDS, TUNING_SEEDS = (200, 1000), range(10), range(100, 105)
TESTS = ("declipping", "packet loss")
EXAMPLE_BUDGET, SPEECH_BUDGET = 100_000, 20_000
EXAMPLE_LEVELS, SPEECH_LEVELS = (1e-1, 1e-2), (1e-2, 1e-3)
EXAMPLE_GRID, SPEECH_GRID = np.arange(0, EXAMPLE_BUDGET + 1, 2), np.arange(0, SPEECH_BUDGET + 1, 2)
EXAMPLE_NOISE, SPEECH_NOISE = 0.1, 1e-3  # distance between the starting points x_0 and x_1
WITHOUT_STEP_3 = "Algorithm 1 without Step 3"


def counts(history: History, levels: tuple[float, ...], scale: float = 1.0) -> dict[str, float]:
    return {f"evaluations_{level:g}": history.evaluations_to(level * scale) for level in levels}


# -------------------------------------------------------------------------------------------- general examples
def run_example(example: str, m: int, seed: int, name: str, method, parameters) -> tuple[dict, np.ndarray]:
    history = run(method, EXAMPLES[example](m, seed), parameters, EXAMPLE_BUDGET, EXAMPLE_NOISE, seed)
    row = {"example": example, "m": m, "seed": seed, "method": name, **counts(history, EXAMPLE_LEVELS),
           "bb_share": history.bb_share}
    return row, history.on_grid(EXAMPLE_GRID)


def examples(workers: int) -> None:
    jobs = [(example, m, seed, name, *METHODS[name])
            for example in EXAMPLES for m in SIZES for seed in SEEDS for name in METHODS]
    output = Parallel(n_jobs=workers)(delayed(run_example)(*job) for job in jobs)
    pd.DataFrame([row for row, _ in output]).to_csv(RESULTS / "examples.csv", index=False)
    curves = {}
    for example in EXAMPLES:
        for m in SIZES:
            for name in METHODS:
                errors = [curve for row, curve in output
                          if (row["example"], row["m"], row["method"]) == (example, m, name)]
                curves[f"{example}|{m}|{name}"] = np.median(errors, axis=0).astype(np.float32)
    np.savez_compressed(RESULTS / "examples_curves.npz", **curves)


# --------------------------------------------------------------------------------------------------- speech
def run_speech(test: str, recording: Recording, name: str, method, parameters) -> tuple[dict, np.ndarray, dict]:
    speech = make_problem(recording, test)
    p = speech.problem.solution
    scale = float(np.linalg.norm(p))
    history = run(method, speech.problem, parameters, SPEECH_BUDGET, SPEECH_NOISE)
    row = {"test": test, "speaker": recording.speaker, "sex": recording.sex, "utterance": recording.utterance,
           "method": name, **counts(history, SPEECH_LEVELS, scale), "bb_share": history.bb_share,
           "snr_observed": snr(speech.clean, speech.observed), "snr_prior": snr(speech.clean, speech.prior),
           "snr_solution": snr(speech.clean, p), "snr_output": snr(speech.clean, history.x)}
    signals = {"clean": speech.clean, "observed": speech.observed, "prior": speech.prior, "output": history.x,
               "corrupted": speech.corrupted}
    return row, history.on_grid(SPEECH_GRID) / scale, signals


def speech(workers: int) -> None:
    methods = {**METHODS, WITHOUT_STEP_3: (algorithm1, Algorithm1(gamma=0.0))}
    jobs = [(test, recording, name, *methods[name]) for test, recording in shown_recordings() for name in methods]
    output = Parallel(n_jobs=workers)(delayed(run_speech)(*job) for job in jobs)
    pd.DataFrame([row for row, _, _ in output]).to_csv(RESULTS / "speech.csv", index=False)
    key = lambda row: f"{row['test']}|{row['sex']}"  # noqa: E731
    np.savez_compressed(RESULTS / "speech_curves.npz", **{
        f"{key(row)}|{row['method']}": curve.astype(np.float32) for row, curve, _ in output
        if row["method"] in METHODS})
    np.savez_compressed(RESULTS / "speech_signals.npz", **{
        f"{key(row)}|{name}": signal for row, _, signals in output if row["method"] == "Algorithm 1"
        for name, signal in signals.items()})


def run_recordings(methods: dict, file: str, workers: int) -> None:
    jobs = [(test, recording, name, *methods[name])
            for test in TESTS for recording in load_recordings("test") for name in methods]
    rows = Parallel(n_jobs=workers)(delayed(lambda *job: run_speech(*job)[0])(*job) for job in jobs)
    pd.DataFrame(rows).to_csv(RESULTS / file, index=False)


def recordings(workers: int) -> None:
    run_recordings(METHODS, "recordings.csv", workers)


# ------------------------------------------------------------------------------- Section 6.1: rule and parameters
def ablation(workers: int) -> None:
    methods = {"Algorithm 1": METHODS["Algorithm 1"], "rule of TLC": (algorithm1, Algorithm1(rule="TLC"))}
    jobs = [(example, m, seed, name, *methods[name])
            for example in EXAMPLES for m in SIZES for seed in SEEDS for name in methods]
    rows = Parallel(n_jobs=workers)(delayed(lambda *job: run_example(*job)[0])(*job) for job in jobs)
    pd.DataFrame(rows).to_csv(RESULTS / "ablation_examples.csv", index=False)
    run_recordings(methods, "ablation_recordings.csv", workers)


def combinations() -> list[Algorithm1]:
    """(mu, d) with d < mu, phi = 1 or the largest of 1.05, 1.15, 1.3, 1.5 below 2/(1+mu), and two choices of
    (theta, eps, xi)."""
    out = []
    for mu in (0.3, 0.5, 0.7, 0.9):
        for d in (0.2, 0.5, 0.8):
            if d < mu:
                largest = max(phi for phi in (1.05, 1.15, 1.3, 1.5) if phi * (1 + mu) < 2)
                for phi in (1.0, largest):
                    for theta, eps, xi in ((0.5, 1.0, 1.5), (0.8, 100.0, 1.1)):
                        out.append(Algorithm1(mu=mu, d=d, phi=phi, theta=theta, eps=eps, xi=xi))
    return out


def tuning_run(instance: tuple, parameters: Algorithm1) -> float:
    """Evaluations of M to the error 0.1 (examples) or the relative error 0.01 (speech)."""
    kind, *arguments = instance
    if kind in EXAMPLES:
        history = run(algorithm1, EXAMPLES[kind](*arguments), parameters, EXAMPLE_BUDGET, EXAMPLE_NOISE,
                      arguments[1], stop_at=0.1)
        return history.evaluations_to(0.1)
    problem = make_problem(arguments[0], kind).problem
    level = 0.01 * float(np.linalg.norm(problem.solution))
    return run(algorithm1, problem, parameters, SPEECH_BUDGET, SPEECH_NOISE, stop_at=level).evaluations_to(level)


def selection(workers: int) -> None:
    """Choose the combination with the smallest geometric mean of (median cost) / (best median cost) over six groups
    of tuning instances: both examples with m = 200 and 1000, and both speech tests."""
    instances = [(f"Example {example}, m = {m}", (example, m, seed))
                 for example in EXAMPLES for m in SIZES for seed in TUNING_SEEDS]
    instances += [(test, (test, recording)) for test in TESTS for recording in load_recordings("tuning")]
    jobs = [(group, instance, k) for group, instance in instances for k in range(len(combinations()))]
    values = Parallel(n_jobs=workers)(delayed(tuning_run)(instance, combinations()[k]) for _, instance, k in jobs)
    frame = pd.DataFrame({"group": [job[0] for job in jobs], "k": [job[2] for job in jobs], "evaluations": values})
    median = frame.fillna(np.inf).groupby(["k", "group"]).evaluations.median().unstack("group")
    score = np.exp(np.log(median / median.min()).mean(axis=1)).rename("score")
    names = [field for field in ("mu", "d", "phi", "theta", "eps", "xi")]
    table = pd.DataFrame([{name: getattr(c, name) for name in names} for c in combinations()])
    table.join(median).join(score).sort_values("score").to_csv(RESULTS / "selection.csv", index=False)


PARTS = {"selection": selection, "examples": examples, "speech": speech, "recordings": recordings,
         "ablation": ablation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=(*PARTS, "all"))
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for name in PARTS if arguments.part == "all" else (arguments.part,):
        print(f"running {name} ...", flush=True)
        PARTS[name](arguments.workers)


if __name__ == "__main__":
    main()
