"""Make the tables and figures of Section 6 from the files in results/ and print the numbers quoted in the text.

Usage: python scripts/make_tables_figures.py
Writes outputs/table{1,2,3,4}.tex, outputs/fig{1,2,3}.pdf and outputs/numbers.txt.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bilevel_vi.methods import METHODS  # noqa: E402
from bilevel_vi.speech import TESTS  # noqa: E402

RESULTS, OUTPUTS = ROOT / "results", ROOT / "outputs"
NAMES = list(METHODS)
OTHERS = NAMES[1:]
CELLS = [("6.1", 200), ("6.1", 1000), ("6.2", 200), ("6.2", 1000)]
SHOWN = [(test, sex) for test in TESTS for sex in ("male", "female")]
FIGURE_TESTS = ("declipping", "packet loss", "random loss 30%")
PANELS = [(test, sex) for sex in ("male", "female") for test in FIGURE_TESTS]  # of Figure 2
JUMPS = ("packet loss", "female")  # Figure 2(e), where B_n shortens the stepsize
STYLE = {"Algorithm 1": ("#0A2A5E", "-", None, 1.8), "TLQ": ("#9C2A1E", "--", "s", 1.1),
         "TLC": ("#2E8B57", "-.", "^", 1.1), "TC": ("#C77C0E", (0, (5, 1)), "D", 1.1),
         "QPTY": ("#7B4EA3", ":", "o", 1.3)}
WIDTH = 6.06
END = r" \\"


# ------------------------------------------------------------------------------------------------------ tables
def median(values: pd.Series) -> float:
    """Median in which a level that is not reached counts as infinity."""
    return float(np.median(values.fillna(np.inf)))


def number(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", r"\,") if np.isfinite(x) else "--"


def column(values: dict[str, float]) -> dict[str, str]:
    """Table entries of one column, with the smallest value in bold."""
    best = min(values.values())
    return {name: rf"\textbf{{{number(v)}}}" if v == best and np.isfinite(v) else number(v)
            for name, v in values.items()}


def write_table(file: str, head: list[str], rows: list[str], columns: str) -> None:
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    (OUTPUTS / file).write_text("\n".join(lines) + "\n", encoding="utf-8")


def power(c: float, p: float) -> str:
    return f"${c:g}/(n+1)^{{{p:g}}}$"


def table1() -> None:
    rows = []
    for name, (_, p) in METHODS.items():
        own = {"Algorithm 1": lambda: rf"$\mu={p.mu:g}$, $d={p.d:g}$, $\phi={p.phi:g}$",
               "TLQ": lambda: rf"$\mu={p.mu:g}$",
               "TLC": lambda: rf"$\mu={p.mu:g}$, relaxation ${p.relaxation:g}$",
               "TC": lambda: rf"$\mu={p.mu:g}$, $\delta={p.delta:g}$, $\tau={p.tau:g}$",
               "QPTY": lambda: rf"$\mu={p.mu:g}$, $\delta={p.delta:g}$, $\ell={p.ell:g}$"}[name]()
        first = f"{p.chi1:g}" if hasattr(p, "chi1") else "--"
        xi = power(1, p.xi) if hasattr(p, "xi") else "--"
        rows.append(" & ".join([name, f"{p.gamma:g}", own, first, f"{p.theta:g}", power(p.eps, 2), xi]) + END)
    write_table("table1.tex", [r"Method & $\gamma$ & Stepsize parameters & Initial stepsize & $\theta$ & $\epsilon_n$ & "
                               r"$\xi_n$" + END], rows, "lclcccc")


def example_medians(runs: pd.DataFrame) -> dict[tuple[str, int, float], dict[str, float]]:
    return {(example, m, level): {name: median(runs[(runs.example == example) & (runs.m == m)
                                                    & (runs.method == name)][f"evaluations_{level:g}"])
                                  for name in NAMES} for example, m in CELLS for level in (0.1, 0.01)}


def speech_counts(runs: pd.DataFrame) -> dict[tuple[str, str, float], dict[str, float]]:
    table = runs.set_index(["test", "sex", "method"])
    return {(test, sex, level): {name: float(np.nan_to_num(table.loc[(test, sex, name), f"evaluations_{level:g}"],
                                                           nan=np.inf)) for name in NAMES}
            for test, sex in SHOWN for level in (0.01, 0.001)}


def counts_table(file: str, values: dict, head: list[str]) -> None:
    columns = [column(v) for v in values.values()]
    write_table(file, head, [" & ".join([name, *(c[name] for c in columns)]) + END for name in NAMES],
                "l" + "r" * len(columns))


def tables(examples: dict, speech: dict, runs: pd.DataFrame) -> None:
    table1()
    levels = " & ".join([r"$10^{-1}$ & $10^{-2}$"] * 4)
    counts_table("table2.tex", examples, [
        r" & \multicolumn{4}{c}{Example 6.1} & \multicolumn{4}{c}{Example 6.2}" + END,
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$m={m}$}}" for _, m in CELLS) + END, f"Method & {levels}" + END])
    ours = runs[runs.method == "Algorithm 1"].set_index(["test", "sex"])
    label = {key: f"{key[0].capitalize()} & {key[1]} {ours.loc[key].speaker}".replace("%", r"\%") for key in SHOWN}
    rows = [" & ".join([label[key], *(column(speech[(*key, level)])[name] for level in (0.01, 0.001) for name in NAMES)]) + END
            for key in SHOWN]
    write_table("table3.tex", [
        r" & & \multicolumn{5}{c}{Relative error $10^{-2}$} & \multicolumn{5}{c}{Relative error $10^{-3}$}" + END,
        " & ".join(["Test & Speaker", *NAMES, *NAMES]) + END], rows, "llrrrrrrrrrr")
    without = runs[runs.method == "Algorithm 1 without Step 3"].set_index(["test", "sex"])
    rows = []
    for key in SHOWN:
        values = [ours.loc[key].snr_observed, ours.loc[key].snr_prior, without.loc[key].snr_output,
                  ours.loc[key].snr_solution]
        entries = [rf"$\mathbf{{{v:.2f}}}$" if v == max(values) else f"${v:.2f}$" for v in values]
        rows.append(" & ".join([label[key], *entries]) + END)
    write_table("table4.tex", [r"Test & Speaker & Observed $b$ & Prior estimate $\bar x$ & Without Step 3 & "
                               r"Bilevel solution $p$" + END], rows, "llcccc")


# ----------------------------------------------------------------------------------------------------- figures
def error_curves(file: str, curves: list[dict[str, np.ndarray]], ylabel: str, height: float, top: float) -> None:
    fig, axes = plt.subplots(2, len(curves) // 2, figsize=(WIDTH, height), sharex=True)
    for ax, panel, tag in zip(axes.flat, curves, "abcdef"):
        for name in NAMES:
            color, line, marker, width = STYLE[name]
            errors = panel[name]
            evaluations = 2 * np.arange(errors.size)
            evaluations, errors = evaluations[evaluations >= 10], errors[evaluations >= 10]
            marks = np.unique(np.searchsorted(evaluations, np.geomspace(10, evaluations[-1], 8)))
            ax.loglog(evaluations, errors, color=color, ls=line, lw=width, marker=marker, markevery=list(marks), ms=3.2,
                      mfc="none", label=name, zorder=3 if name == "Algorithm 1" else 2)
        ax.grid(True, which="major", alpha=0.25)
        ax.text(0.015, 0.04, f"({tag})", transform=ax.transAxes, va="bottom", ha="left")
    for ax in axes[1]:
        ax.set_xlabel("evaluations of $M$")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=len(NAMES), frameon=False,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=2.4)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(OUTPUTS / file)
    plt.close(fig)


def window(clean: np.ndarray, observed: np.ndarray, output: np.ndarray, bad: np.ndarray, width: int) -> slice:
    """Among the windows with 20% to 40% corrupted samples, centred in the middle third, and at least the mean energy of
    the recording, the one in which the SNRs of b and of the output are closest to those of the whole recording."""
    def total(values: np.ndarray) -> np.ndarray:
        return np.convolve(values, np.ones(width), mode="valid")

    energy, share = total(clean**2), total(bad.astype(float)) / width
    distance = np.zeros(energy.size)
    for x in (observed, output):
        error = (x - clean) ** 2
        distance += np.abs(np.log(np.maximum(total(error), 1e-12) / np.maximum(energy, 1e-12))
                           - np.log(error.sum() / (clean @ clean)))
    starts = np.arange(energy.size)
    places = np.arange(clean.size) * bad
    centre = total(places.astype(float)) / np.maximum(total(bad.astype(float)), 1) - starts
    inside = ~bad[starts] & ~bad[starts + width - 1] & (centre > width / 3) & (centre < 2 * width / 3)
    allowed = inside & (share > 0.2 - 1e-9) & (share < 0.4 + 1e-9) & (energy >= width * np.mean(clean**2))
    start = int(np.argmin(np.where(allowed, distance, np.inf)))
    return slice(start, start + width)


def waveforms(signals) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 3.35))
    for ax, test, tag, width in zip(axes, FIGURE_TESTS, "abc", (140, 400, 140)):
        signal = {name: signals[f"{test}|male|{name}"] for name in ("clean", "observed", "prior", "output", "corrupted")}
        part = window(signal["clean"], signal["observed"], signal["output"], signal["corrupted"], width)
        t = 1000 * np.arange(width) / 8000
        for k in np.flatnonzero(signal["corrupted"][part]):
            ax.axvspan(t[k] - 500 / 8000, t[k] + 500 / 8000, color="0.9", lw=0)
        ax.plot(t, signal["clean"][part], color="0.55", lw=2.2, label="clean signal")
        ax.plot(t, signal["observed"][part], color="#9C2A1E", lw=0.9, ls="--", label="observed $b$")
        ax.plot(t, signal["output"][part], color="#0A2A5E", lw=1.9, label="Algorithm 1")
        ax.plot(t, signal["prior"][part], color="#E08A00", lw=1.1, ls=":", label=r"prior estimate $\bar x$")
        ax.set_xlim(t[0], t[-1])
        ax.margins(y=0.2)
        ax.set_ylabel("amplitude")
        ax.text(0.008, 0.95, f"({tag})", transform=ax.transAxes, va="top", ha="left")
    axes[-1].set_xlabel("time (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=0.5)
    fig.savefig(OUTPUTS / "fig3.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------- numbers in the text
def ratios(values: dict, name: str | None = None) -> list[float]:
    """Cost of one method (or of the best of TLQ, TC and QPTY) divided by the cost of Algorithm 1."""
    cost = (lambda v: v[name]) if name else (lambda v: min(v["TLQ"], v["TC"], v["QPTY"]))
    return [cost(v) / v["Algorithm 1"] for v in values.values()]


def lead(curves: dict[str, np.ndarray]) -> int:
    """Number of evaluations from which the curve of Algorithm 1 stays below the others."""
    above = np.flatnonzero(curves["Algorithm 1"] >= np.min([curves[name] for name in OTHERS], axis=0))
    return 2 * int(above.max()) + 2


def numbers(examples: dict, speech: dict, runs: dict[str, pd.DataFrame], example_curves: list, speech_curves: dict) -> str:
    selected = runs["selection"].iloc[0]
    at_level = {key: value for key, value in examples.items() if key[2] == 0.1}
    changes, exception = [], []
    for file, keys, levels in (("ablation_examples", ["example", "m"], (0.1, 0.01)),
                               ("ablation_speech", ["test", "sex"], (0.01, 0.001))):
        for key, cell in runs[file].groupby(keys):
            for level in levels:
                a, b = (median(cell[cell.method == name][f"evaluations_{level:g}"])
                        for name in ("Algorithm 1", "rule of TLC"))
                (exception if key == JUMPS else changes).append(b / a - 1)
    bb = max(frame[frame.method == "Algorithm 1"].bb_share.max() for frame in (runs["examples"], runs["speech"]))
    speech_runs = runs["speech"]
    ours = speech_runs[speech_runs.method == "Algorithm 1"]
    without = speech_runs[speech_runs.method == "Algorithm 1 without Step 3"]
    random_loss = ours.test.str.startswith("random loss")
    gain, over_prior = ours.snr_solution - ours.snr_observed, (ours.snr_solution - ours.snr_prior)[random_loss]
    lines = [
        "Section 6.1",
        f"  chosen parameters: mu = {selected.mu:g}, d = {selected.d:g}, phi = {selected.phi:g}, theta = {selected.theta:g}, "
        f"eps_n = {selected.eps:g}/(n+1)^2, xi_n = 1/(n+1)^{selected.xi:g}  ({len(runs['selection'])} combinations)",
        f"  B_n is the smallest term in at most {100 * bb:.2f}% of the iterations of a run",
        f"  with the rule of TLC the numbers of evaluations change by at most {100 * max(abs(c) for c in changes):.1f}%, "
        "and for the female speaker in packet loss by " + " and ".join(f"{100 * c:.1f}%" for c in exception),
        "Section 6.2",
        "  TLC / Algorithm 1: " + ", ".join(f"Example {k[0]}, m = {k[1]}, {k[2]:g}: {r:.2f}"
                                             for k, r in zip(examples, ratios(examples, "TLC"))),
        f"  best of TLQ, TC, QPTY / Algorithm 1 at 0.1: {min(ratios(at_level)):.1f} to {max(ratios(at_level)):.1f}",
        f"  Algorithm 1 has the smallest median error from {max(lead(c) for c in example_curves)} evaluations on",
        "Section 6.3",
        f"  TLC / Algorithm 1: {min(ratios(speech, 'TLC')):.1f} to {max(ratios(speech, 'TLC')):.1f}",
        f"  best of TLQ, TC, QPTY / Algorithm 1: at least {np.floor(10 * min(ratios(speech))) / 10:.1f}",
        "  the curve of Algorithm 1, except in Figure 2(e), is the lowest from "
        f"{max(lead(c) for key, c in speech_curves.items() if key != JUMPS)} evaluations on",
        f"  SNR of p minus SNR of b: {gain[~random_loss].min():.1f} to {gain[~random_loss].max():.1f} dB for declipping and "
        f"packet loss, {gain[random_loss].min():.1f} to {gain[random_loss].max():.1f} dB for random loss",
        f"  SNR of p minus SNR of the prior estimate for random loss: {over_prior.min():.1f} to {over_prior.max():.1f} dB",
        f"  SNR without Step 3: {without.snr_output.min():.1f} to {without.snr_output.max():.1f} dB",
        f"  largest |SNR of the output - SNR of p|: {(ours.snr_output - ours.snr_solution).abs().max():.4f} dB",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5, "axes.labelsize": 8.5,
                         "legend.fontsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    runs = {file: pd.read_csv(RESULTS / f"{file}.csv", dtype={"speaker": str, "example": str}) for file in
            ("selection", "examples", "speech", "ablation_examples", "ablation_speech")}
    examples, speech = example_medians(runs["examples"]), speech_counts(runs["speech"])
    tables(examples, speech, runs["speech"])
    stored = np.load(RESULTS / "examples_curves.npz")
    example_curves = [{name: stored[f"{example}|{m}|{name}"] for name in NAMES} for example, m in CELLS]
    error_curves("fig1.pdf", example_curves, r"$\|x_n-p\|$", 2.9, 0.945)
    stored = np.load(RESULTS / "speech_curves.npz")
    speech_curves = {key: {name: stored[f"{key[0]}|{key[1]}|{name}"] for name in NAMES} for key in SHOWN}
    error_curves("fig2.pdf", [speech_curves[key] for key in PANELS], r"$\|x_n-p\|/\|p\|$", 3.6, 0.945)
    waveforms(np.load(RESULTS / "speech_signals.npz"))
    text = numbers(examples, speech, runs, example_curves, speech_curves)
    (OUTPUTS / "numbers.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
