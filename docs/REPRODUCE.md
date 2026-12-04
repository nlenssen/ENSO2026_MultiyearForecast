# Reproducing the figures and the numbers

There are two ways: from the data bundle (minutes on one core), or the whole chain from the pinned inputs (about
half an hour on a cluster that holds the inputs). Both give `paper/fig1_context.{png,pdf}`, `paper/fig2_forecast.{png,pdf}` and
`paper/numbers.txt`.

## 1 Environment

```bash
conda env create -f environment.yml      # creates the environment enso2026
conda activate enso2026
```

`environment.yml` pins the versions of the NCAR environment `npl` the paper was made with (Python 3.12.11, numpy
1.26.4, scipy 1.16.0, xarray 2025.7.1, netCDF4 1.7.2, matplotlib 3.10.3, FreeType 2.13.3, BLIS as the BLAS). The
code is run from the folder of the repository with that folder on the Python path (`PYTHONPATH=.`).

`enso2026/settings.py` holds `DATA`, the folder everything is written to. As it stands it is the folder of
the repository, which holds the data bundle (`figure_inputs/`, 72 MB): the figure step needs no setting. For the
whole chain, set `DATA` to a folder with room for 20 GB; the chain also needs the paths of the input files
(`docs/INPUTS.md`).

## 2 From the data bundle

1. The bundle is the folder `figure_inputs/` of the repository (`docs/DATA_BUNDLE.md`). To check its files:

   ```bash
   (cd figure_inputs && sha256sum -c SHA256SUMS)
   ```

2. Draw the figures and write the numbers:

   ```bash
   PYTHONPATH=. python steps/s13_figures.py
   ```

3. Or leave `paper/` as it is and check that the bundle gives it again:

   ```bash
   PYTHONPATH=. python tests/test_numbers.py
   ```

   The test draws both figures into a temporary folder and passes if every pixel of the two PNG files and every line
   of the numbers file (except the first, which holds the date and the commit) equals what is in `paper/`.

The figures are set in Liberation Sans. The code takes the font files of `third_party/fonts` on every machine and
not a copy of the font that may be installed, so the letters do not depend on the fonts of the machine. (Version
1.0.0 took Arial or Helvetica first where they were installed.)

## 3 The whole chain

The chain needs the input files of `docs/INPUTS.md` at the paths in `inputs/*.csv`, and `DATA` in
`enso2026/settings.py` set to a folder with room for 20 GB. It writes its own `figure_inputs/` there and draws the
figures from it; the bundle of the repository is not touched. (The data of `paper/` were made with `DATA` on NCAR's
glade file system; the bundle of the repository is a copy of the `figure_inputs/` written there.) On NCAR's casper:

```bash
export PBS_ACCOUNT=<project code>             # the project the jobs are charged to
bash jobs/submit_all.sh                       # in the environment npl
CONDA_ENV=enso2026 bash jobs/submit_all.sh    # or in the pinned environment
```

This submits twelve PBS jobs, each after the ones it needs; logs go to `jobs/logs/`. The project code is not in
the scripts: `jobs/submit_all.sh` hands `PBS_ACCOUNT` to `qsub -A`. A single step is submitted as the example in
`jobs/run.pbs` shows (make `jobs/logs/` first).

Without PBS, run the steps in order from the folder of the repository:

```bash
export PYTHONPATH=. NCPUS=8 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in steps/s0[0-9]_*.py steps/s1[0-3]_*.py; do python "$s" || break; done
```

| Step | Makes | Cores | Memory | Wall time on casper |
|---|---|---|---|---|
| `s00` | Check of the input files | 16 | 20 GB | 1 min |
| `s01`, `s02` | Observations | 1 | 24 GB | 3 to 4 min |
| `s03` | Control runs on the Indo-Pacific box | 8 | 60 GB | 1 to 2 min |
| `s04`, `s05` | Model-analog forecasts; every October of the control runs | 1 | 16 GB | 2 min |
| `s06` | Analogs for the cross-model test | 1 | 60 GB | 1 min |
| `s07` | CSLIM trained on observations | 8 | 24 GB | 2 min |
| `s08` | CSLIM of each library run | 8 | 80 GB | 1 min |
| `s09` | XRO indices | 8 | 100 GB | under 1 min |
| `s10` (`forecast hindcasts`) | XRO forecast of 2026 and hindcasts | 1 | 16 GB | under 1 min |
| `s10` (`cross`) | XRO cross-model forecasts | 33 | 100 GB | 19 min |
| `s11` | Cross-model scores | 1 | 16 GB | under 1 min |
| `s12`, `s13` | The bundle; the figures and the numbers | 1 | 16 GB | under 1 min |

Memory is what the jobs ask for, not what they were measured to use. The times are the run times of the jobs, each
step with the cores of the table as its workers. With the jobs running side by side as `jobs/submit_all.sh` orders
them, the whole chain took 34 minutes from submission to the figures (2026-12-03): 19 of them are the XRO
cross-model step, and about 9 were spent waiting in the queue. That step forecasts every October start of the
validation runs from each of the 33 library runs. A library run takes about 19 minutes on one core and each worker
takes one run at a time, so the step needs 33 cores to end in 19 minutes (with 32 it took 37).

Step `s00` fails if any input file differs from its pinned size or sha256, and no other step runs then.

## 4 What "exactly" means, and what it was checked against

| Check | Result |
|---|---|
| Version 1.0.0 against the research code of the study. The repository was carried over module by module from the research repository, frozen at the commit that made the figures of the paper as they were on 2026-12-02. Every product of every step was compared with the product of the research code, value by value | Equal: no difference in any product, in the pixels of both figures, or in the text and images of both PDF files. The numbers file is the research code's with 8 lines dropped (scores that no panel shows) and 26 lines reworded; no number in it changed |
| Every change since version 1.0.0 (`docs/METHODS.md`, section 13), one commit at a time, against the state before it | Each changed only the products, the panels and the lines of the numbers file it was meant to change |
| A clean clone of version 1.1.0, the whole chain into an empty folder, in the environment `npl`, against the data, the figures and the numbers of `paper/` | Both figures byte for byte, the numbers file line for line. Of the 202 product files 158 are equal in every value; 44 CSLIM files, and files made from them, differ in the last bits (the operators and EOFs of the 33 library runs by 1.3e-13 at most; forecasts stored as 32-bit numbers by 2.4e-07 K at most; one CSLIM score by 3e-14). The CSLIM step of the library runs ran on another kind of processor in this clone (Intel Cascade Lake; the data of `paper/` were made on AMD Genoa nodes). In an earlier clean clone with that step on a Genoa node, 12 CSLIM files differed |
| The same in the pinned environment `enso2026` | Both figures byte for byte, the numbers file line for line. Of the 202 product files 151 are equal in every value, among them all observations, control-run files, analogs, XRO indices and hindcasts; 51 CSLIM and XRO files differ by rounding (64-bit values by 1e-13 at most, 32-bit values by 5e-07 K at most) |
| The figure step alone in the pinned environment, from the bundle | Both figures byte for byte, the numbers file line for line |

The two clean clones were made one commit before the sampling range of the MMM bar was added to the numbers file.
That commit changes the figure step only (six lines more, no pixel), and the figure step was then run again in both
environments: the same figures and the same numbers in both.

Figure 1 was laid out again at its printed size after these checks (version 1.1.1): its numbers were compared line
for line (one line, the size of the figure, differs) and Figure 2 pixel for pixel. One line was added to the
numbers of Figure 1 after that: the observed count of La Niña in two winters in a row. The cross-model score of
the MMM was added to Figure 2 (c) last: the scoring step (`s11`) was run again on the products of the chain, the
rows of the four methods in the scores file are unchanged in every value, and outside panel (c) no pixel of Figure
2 changed.

The comparison scripts and the research repository are not part of this repository, and neither is the development
history with versions 1.0.0 and 1.1.0 and the single commits between them: the public repository starts at version
1.1.1.

Every random number comes from a seed in `enso2026/settings.py` (`docs/METHODS.md`, section 11), and the steps
that run in parallel give the same result for any number of workers. The linear algebra of the CSLIM (matrix
logarithms, eigenvectors) and of the XRO is not bit-reproducible from one node or library build to the next: the
differences are those of the table, and no pixel and no printed digit changed in any run. On another machine a
difference of this size could change the last printed digit of a number that sits on a rounding edge. The steps
were run with one thread per process (`jobs/run.pbs` sets `OMP_NUM_THREADS` to 1).

## 5 Tests

```bash
PYTHONPATH=. python tests/test_units.py
PYTHONPATH=. python tests/test_numbers.py
PYTHONPATH=. python tests/test_cslim_reference.py      # needs VIMONT_CSLIM
PYTHONPATH=. python tests/test_xro_supplied.py         # needs the two supplied XRO files
```

Each file also runs under pytest (not in `environment.yml`), where a test whose files are missing is skipped.

| Test | Checks | Needs |
|---|---|---|
| `test_units.py` | The pure functions: grid numerics, the winter rule, the statistics of the figures | Nothing |
| `test_numbers.py` | Both figures and the numbers file from the bundle (section 2) | The bundle |
| `test_cslim_reference.py` | The CSLIM operators built here from the published state vector equal the published operators to rounding | The published folder of Vimont, Zweifel and Vizcarra (2026, Zenodo); set `VIMONT_CSLIM` to it |
| `test_xro_supplied.py` | The vendored XRO, trained on the supplied index file, gives the supplied forecast file to rounding (4e-11 K) | The two files of T. Xu (`inputs/third_party_files.csv`) |

The last two tests need files that are not in the bundle.
