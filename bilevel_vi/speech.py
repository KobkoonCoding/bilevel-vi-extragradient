"""Section 6.3: restoration of clipped and lost speech samples.

The observed signal b comes from A x_true, where A is tridiagonal with entries 0.2, 0.6, 0.2. With Gamma the set of the
signals that are consistent with b, the lower-level solution set is S = {x in [-1, 1]^m : Ax in Gamma}. The lower-level
operator is M(x) = A^T r(x) / (1 + ||r(x)||^2 / sigma^2) with r(x) = Ax - P_Gamma(Ax), and F(x) = x - x_bar.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import osqp
import pandas as pd
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_toeplitz

from bilevel_vi.core import Problem

DATA = Path(__file__).resolve().parents[1] / "data"
SAMPLING_RATE = 8000
CLIPPED_SHARE = 0.10
LOST_SHARE = 0.20
GAP = 80            # 10 ms
AR_ORDER = 32
AR_CONTEXT = 400    # samples on each side of a gap
SIGMA_FACTOR = 0.1
START_SEED = 2026


@dataclass(frozen=True, eq=False)
class Recording:
    speaker: str
    sex: str
    utterance: str
    samples: np.ndarray


@dataclass(frozen=True, eq=False)
class SpeechProblem:
    problem: Problem
    clean: np.ndarray
    observed: np.ndarray
    prior: np.ndarray    # x_bar
    corrupted: np.ndarray
    lower: np.ndarray    # Gamma = {v : lower <= v <= upper}
    upper: np.ndarray


def load_recordings(part: str) -> list[Recording]:
    """The 36 recordings of the paper (part "test") or the four on which the settings were chosen (part "tuning")."""
    table = pd.read_csv(DATA / "recordings.csv", dtype=str)
    samples = np.load(DATA / "recordings.npz")
    return [Recording(row.speaker, row.sex, row.utterance, samples[row.utterance])
            for row in table[table.part == part].itertuples()]


def shown_recordings() -> list[tuple[str, Recording]]:
    """The four recordings of Table 3. The reader identifiers are sorted as strings. The first male and female speakers
    are used for declipping and the second ones for packet loss, with the first utterance of each."""
    recordings = load_recordings("test")
    shown = []
    for k, test in enumerate(("declipping", "packet loss")):
        for sex in ("male", "female"):
            speaker = sorted({r.speaker for r in recordings if r.sex == sex})[k]
            shown.append((test, min((r for r in recordings if r.speaker == speaker), key=lambda r: r.utterance)))
    return shown


def channel(m: int) -> sp.csr_matrix:
    return sp.diags([0.2, 0.6, 0.2], [-1, 0, 1], shape=(m, m), format="csr")


# ------------------------------------------------------------------------------------------ observed signals
def _clip_level(z: np.ndarray) -> float:
    """Level at which 10% of the samples are clipped."""
    count = int(round(CLIPPED_SHARE * z.size))
    sizes = np.sort(np.abs(z))[::-1]
    return float(0.5 * (sizes[count - 1] + sizes[count]))


def _received_samples(m: int) -> np.ndarray:
    """False on gaps of 80 samples at random positions that cover 20% of the signal and do not touch each other."""
    rng = np.random.default_rng(0)
    count = int(round(LOST_SHARE * m / GAP))
    kept = m - count * GAP
    cuts = np.sort(rng.choice(kept - count, size=count, replace=False)) + np.arange(count)
    received = np.ones(m, dtype=bool)
    for k, cut in enumerate(cuts):
        start = int(cut) + k * GAP
        received[start: start + GAP] = False
    return received


def spline_interpolation(b: np.ndarray, corrupted: np.ndarray) -> np.ndarray:
    index = np.arange(b.size)
    spline = CubicSpline(index[~corrupted], b[~corrupted])(index)
    return np.clip(np.where(corrupted, spline, b), -1.0, 1.0)


def ar_interpolation(b: np.ndarray, lost: np.ndarray) -> np.ndarray:
    """Least-squares autoregressive interpolation of every gap (Janssen, Veldhuis and Vries, 1986)."""
    x = b.copy()
    starts = np.flatnonzero(lost & ~np.concatenate([[False], lost[:-1]]))
    ends = np.flatnonzero(lost & ~np.concatenate([lost[1:], [False]])) + 1
    for start, end in zip(starts, ends):
        coefficients = _ar_coefficients(x, lost, start, end)
        if coefficients is None:
            continue
        first, last = max(start - AR_ORDER, 0), min(end + AR_ORDER, x.size)
        rows = last - first - AR_ORDER
        if rows <= 0:
            continue
        prediction_error = np.zeros((rows, last - first))
        for row in range(rows):
            prediction_error[row, row: row + AR_ORDER + 1] = coefficients[::-1]
        unknown = np.zeros(last - first, dtype=bool)
        unknown[start - first:] = lost[start:last]  # this gap and any later gap in the window
        known = np.where(unknown, 0.0, x[first:last])
        fill = np.linalg.lstsq(prediction_error[:, unknown], -prediction_error @ known, rcond=None)[0]
        x[start:end] = np.clip(fill[: end - start], -1.0, 1.0)
    return x


def _ar_coefficients(x: np.ndarray, lost: np.ndarray, start: int, end: int) -> np.ndarray | None:
    """Coefficients estimated from the available samples on both sides of the gap."""
    left, right = max(start - AR_CONTEXT, 0), min(end + AR_CONTEXT, x.size)
    later = np.flatnonzero(~lost[end:right]) + end
    pieces = [x[left:start], *(x[part] for part in np.split(later, np.flatnonzero(np.diff(later) > 1) + 1))]
    r = np.zeros(AR_ORDER + 1)
    for piece in pieces:
        if piece.size > AR_ORDER:
            r += np.array([np.dot(piece[: piece.size - k], piece[k:]) for k in range(AR_ORDER + 1)])
    if r[0] <= 0:
        return None
    r[0] *= 1.0 + 1e-6
    return np.concatenate([[1.0], -solve_toeplitz(r[:AR_ORDER], r[1:])])


# ------------------------------------------------------------------------------------------- bilevel problem
def _solution(A: sp.csr_matrix, lower: np.ndarray, upper: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """p = P_S(x_bar), computed with OSQP."""
    m = prior.size
    rows = np.flatnonzero(np.isfinite(lower) | np.isfinite(upper))
    constraints = sp.vstack([A[rows], sp.identity(m)], format="csc")
    solver = osqp.OSQP()
    solver.setup(sp.identity(m, format="csc"), -prior, constraints, np.concatenate([lower[rows], np.full(m, -1.0)]),
                 np.concatenate([upper[rows], np.full(m, 1.0)]), verbose=False, eps_abs=1e-10, eps_rel=1e-10,
                 max_iter=200000, polishing=True)
    result = solver.solve()
    if result.info.status not in ("solved", "solved inaccurate"):
        raise RuntimeError(f"OSQP: {result.info.status}")
    return np.asarray(result.x, dtype=float)


def make_problem(recording: Recording, test: str) -> SpeechProblem:
    """The bilevel problem of a recording for the test "declipping" or "packet loss"."""
    clean = recording.samples
    m = clean.size
    A = channel(m)
    z = A @ clean
    if test == "declipping":
        c = _clip_level(z)
        b = np.clip(z, -c, c)
        high, low = b >= c, b <= -c
        corrupted = high | low
        lower = np.where(high, c, np.where(low, -np.inf, b))
        upper = np.where(low, -c, np.where(high, np.inf, b))
        prior = spline_interpolation(b, corrupted)
    elif test == "packet loss":
        received = _received_samples(m)
        corrupted = ~received
        b = np.where(received, z, 0.0)
        lower = np.where(received, z, -np.inf)
        upper = np.where(received, z, np.inf)
        prior = ar_interpolation(b, corrupted)
    else:
        raise ValueError(f"unknown test {test!r}")

    At = A.T.tocsr()
    sigma2 = (SIGMA_FACTOR * np.linalg.norm(b)) ** 2

    def M(x: np.ndarray) -> np.ndarray:
        Ax = A @ x
        r = Ax - np.clip(Ax, lower, upper)
        return (At @ r) / (1.0 + float(r @ r) / sigma2)

    x0 = np.random.default_rng(START_SEED).uniform(-0.5, 0.5, m)
    problem = Problem(M=M, F=lambda x: x - prior, project=lambda x: np.clip(x, -1.0, 1.0), x0=x0,
                      solution=_solution(A, lower, upper, prior))
    return SpeechProblem(problem, clean, b, prior, corrupted, lower, upper)


def snr(clean: np.ndarray, x: np.ndarray) -> float:
    """Signal-to-noise ratio in dB."""
    return float(20.0 * np.log10(np.linalg.norm(clean) / np.linalg.norm(clean - x)))
