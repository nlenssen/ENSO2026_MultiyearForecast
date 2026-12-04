# ENSO2026_MultiyearForecast

Code and figure data behind the two figures of the paper on multiyear forecasts of ENSO from the strong El Niño of
2026. Four methods forecast Niño3.4 from the state of October 2026 through the winters of 2027/28 and 2028/29:

| Method | In short | Reference |
|---|---|---|
| MA | Model analogs: the closest states in 42 control runs, and what followed them | Ding et al. (2018), Lenssen et al. (2024) |
| AI-MA | AI-optimized model analogs, forecasts supplied by K. Toride | Toride et al. (2025) |
| CSLIM | Cyclostationary linear inverse model, trained on observations | Vimont et al. (2026) |
| XRO | Extended nonlinear recharge oscillator, trained on observations | Zhao et al. (2024) |

The repository reproduces `paper/fig1_context.{png,pdf}`, `paper/fig2_forecast.{png,pdf}` and every number of
`paper/numbers.txt` exactly.

![Figure 1](paper/fig1_context.png)

![Figure 2](paper/fig2_forecast.png)

## Two ways to reproduce

| | Needs | Makes |
|---|---|---|
| From the data bundle | The bundle in `figure_inputs/` (72 MB, part of the repository; `docs/DATA_BUNDLE.md`), a few minutes on one core | Both figures and the numbers file |
| The whole chain | The 95 GB of pinned inputs (`docs/INPUTS.md`), about half an hour on a cluster | Everything, bundle included |

```bash
conda env create -f environment.yml && conda activate enso2026
PYTHONPATH=. python steps/s13_figures.py      # the two figures and paper/numbers.txt
PYTHONPATH=. python tests/test_numbers.py     # the same pixels and the same numbers as in paper/
```

`docs/REPRODUCE.md` has the details, the whole chain and what "exactly" was checked against.

## Layout

| Path | Holds |
|---|---|
| `enso2026/` | The code. `settings.py` holds every path and constant; one module per method or task |
| `steps/` | The chain, `s00` to `s13`: each step is a few lines that call the modules |
| `jobs/` | PBS runner and the script that submits the chain (NCAR casper) |
| `inputs/` | The lists that pin every input file by size and sha256 |
| `paper/` | The two figures and the numbers behind them |
| `figure_inputs/` | The data bundle: the 13 files the figure step reads, and their checksums |
| `tests/` | Unit tests, the figure test, and two tests against published or supplied results |
| `docs/` | `METHODS.md`, `INPUTS.md`, `DATA_BUNDLE.md`, `REPRODUCE.md` |
| `record/` | Scripts that made the input files before this repository; a record, not part of the chain |
| `third_party/` | XRO 1.0.4 (S. Zhao) and the font Liberation Sans, both unchanged |

## The chain

| Step | Makes |
|---|---|
| `s00` | Check of every input file against its sha256 |
| `s01`, `s02` | Observations: ORAS5 sea level, ERSSTv5 SST, Niño3.4, thermocline index |
| `s03` | Control runs on the tropical Indo-Pacific box |
| `s04`, `s05` | Model-analog forecasts of every October start; every October of the control runs |
| `s06` | Analogs for the cross-model test |
| `s07`, `s08` | CSLIM: trained on observations; trained on each library run |
| `s09`, `s10` | XRO: indices; the 2026 forecast, hindcasts, cross-model forecasts |
| `s11` | Cross-model scores |
| `s12` | The data bundle |
| `s13` | The two figures and the numbers file |

## Methods and known issues

`docs/METHODS.md` describes each method as the code implements it, every deliberate difference from the published
methods with its size, the changes since version 1.0.0, and the known issues and open points (section 13).

## Licenses and credit

- Code: MIT (`LICENSE`).
- Data bundle (`figure_inputs/`): CC BY 4.0 for the ten files made here; three files of other people are included
  with their permission and stay theirs. The sources of the data and their terms are in `docs/DATA_BUNDLE.md`.
- `third_party/XRO`: S. Zhao, CC BY 4.0 (`third_party/XRO/README.md`).
- `third_party/fonts`: Liberation Sans, GPL v2 with font exception (`third_party/fonts/README.md`).
- `enso2026/cslim.py` is a port of the MATLAB code of Vimont, Zweifel and Vizcarra (2026, Zenodo), which its authors
  released under CC BY 4.0. What the port changes and adds is in the header of the module and in `docs/METHODS.md`,
  section 12.2.

To cite: `CITATION.cff`.
