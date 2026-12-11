# bilevel-vi-extragradient

Code and stored results for the numerical experiments of the paper

> Vahid Darvish, Kobkoon Janngam and Suthep Suantai, *An Inertial Barzilai–Borwein Subgradient Extragradient Method for Bilevel Variational Inequalities in Hilbert Spaces*.

**Listening examples:** <https://kobkooncoding.github.io/bilevel-vi-extragradient/>

## Contents

| Path | Content |
|---|---|
| `bilevel_vi/methods.py` | Algorithm 1 and the four compared methods (TLQ, TLC, TC, QPTY) |
| `bilevel_vi/examples.py` | Examples 6.1 and 6.2 |
| `bilevel_vi/speech.py` | the speech restoration problem of Section 6.3 |
| `bilevel_vi/core.py` | the loop that runs a method and counts the evaluations of M |
| `scripts/` | the experiments, the tables and the figures |
| `data/` | the speech recordings |
| `results/` | the results used in the paper |
| `docs/` | the web page with the listening examples |

## Reproducing the paper

Install the packages and run the commands from the main folder of the repository.

```
pip install -r requirements.txt
python -m pytest
python scripts/make_tables_figures.py
```

The last command reads the stored results and writes Tables 1–4, Figures 1–3 and the numbers quoted in Section 6 to `outputs/`. It takes a few seconds.

To compute the results again:

```
python scripts/run_experiments.py all --workers 8
python scripts/make_tables_figures.py
```

This takes about 30 minutes on a laptop with 16 cores. A single part can be run with one of the following names instead of `all`.

| Part | Content | In the paper |
|---|---|---|
| `selection` | choice of the parameters of Algorithm 1 on tuning instances | Section 6.1 |
| `examples` | Examples 6.1 and 6.2 | Table 2, Figure 1 |
| `speech` | the ten speech problems | Tables 3 and 4, Figures 2 and 3 |
| `ablation` | Algorithm 1 with the stepsize rule of TLC | Section 6.1 |

`python scripts/make_audio.py` writes the audio files of the listening page.

## Data

`data/recordings.npz` holds ten utterances of the test-clean subset of [LibriSpeech](https://www.openslr.org/12), resampled to 8 kHz and scaled to the peak value 0.95. `data/recordings.csv` lists them: six are used in the tests, and four were used to choose the settings. The two recordings of the test with random loss were chosen for their low energy above 1 kHz, which makes lost samples easier to restore. Only the clean signals were used for this choice. `scripts/prepare_recordings.py` builds the file from the original corpus.

V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "Librispeech: an ASR corpus based on public domain audio books," Proc. IEEE ICASSP 2015, pp. 5206–5210, [doi:10.1109/ICASSP.2015.7178964](https://doi.org/10.1109/ICASSP.2015.7178964).

## Software

The results were computed with Python 3.13 and the package versions in `requirements.txt`, and each run used one thread. On another machine, the numbers of evaluations may differ slightly because of rounding.

## Citation

Please cite the paper and the archived code: V. Darvish, K. Janngam and S. Suantai, *bilevel-vi-extragradient*, Zenodo, 2026, [doi:10.5281/zenodo.25056489](https://doi.org/10.5281/zenodo.25056489).

## License

The code is under the MIT license (`LICENSE`). The recordings in `data/` and the audio files in `docs/audio/` are derived from LibriSpeech and are under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The changes made to them are described on the listening page.
