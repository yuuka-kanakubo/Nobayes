# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A series of standalone Jupyter notebooks that learn the **inverse map** of the JETSCAPE Bayesian
analysis: given 123 simulated soft observables of Pb+Pb 2.76 TeV collisions, predict the 17 QGP
model parameters that produced them, `θ̂ = f(y)`. The official analysis runs forward
(parameters → emulator → observables) and inverts with MCMC; these notebooks regress the inverse
directly and ask how much of the posterior information a point estimator can recover.

There is no package, no test suite, no build. Each notebook is the deliverable, written as a
narrative with long markdown cells that state a question, run the experiment, and report the
answer — including negative results. Match that style when editing.

## Data lives in a sibling repo

All inputs come from `/lustre1/home/yukanaku/js-sims-bayes/` (read-only here; it has its own
CLAUDE.md describing the dataset layout). Notebooks hard-code:

```python
REPO   = '/lustre1/home/yukanaku/js-sims-bayes/'
DESIGN = REPO + 'production_designs/design_pts_Pb_Pb_2760_production/'
OBS    = REPO + 'model_calculations/production_500pts_Pb_Pb_2760/Obs/'
MAPDIR = REPO + 'model_calculations/MAP/'
sys.path.insert(0, REPO + 'src')
from bins_and_cuts import obs_cent_list as ocl   # {observable: [centrality bins]}
```

* `Obs/main.dat` (500 design points) → training `X`; `Obs/validation.dat` (100 points) → test `X`.
  These are separate Latin-hypercube samples of the same prior box, so no train/test split is done.
* `design_points_{main,validation}_PbPb-2760.dat` → targets `y`, joined **by row order**.
  `design_ranges_main_*.dat` gives prior min/max; `design_labels_PbPb-2760.dat` gives TeX labels.

### Binary `.dat` dtype — the one real trap

`Obs/*.dat` are raw NumPy structured arrays with no header. The production files hold **one
system**:

```python
dtype = np.dtype([(SYSTEM, [(o, [('mean', float, len(c)), ('err', float, len(c))])
                            for o, c in ocl[SYSTEM].items()], N_MODELS)])
```

But `MAP/Grad/Obs/obs_Pb-Pb-2760.dat` was written with the **all-systems** dtype, fields in the
order `['Pb-Pb-2760', 'Au-Au-200']`, despite the filename. Reading it with a single-system dtype
fails silently and returns garbage. Always keep the size assertion the MAP notebooks use:

```python
assert os.path.getsize(path_map) == dtype_map.itemsize, 'unexpected MAP file layout'
```

## Running

Anaconda `base` env (`~/anaconda3`), Python 3.9, scikit-learn 1.0.2, numpy 1.26.4, pandas 1.4.4,
joblib, scipy, matplotlib. Launch with `jupyter notebook` (v6.4; the server log is gitignored as
`notebook.log`). Notebooks are committed **with outputs** — a saved notebook is ~1 MB and the diff
is mostly base64 PNGs.

To re-run one end to end:

```bash
jupyter nbconvert --to notebook --execute --inplace 20260918_MAP_uncertainty_ridge.ipynb
```

Expect minutes to tens of minutes: the GP fits 17 independent regressors, the MLP notebook trains a
20-seed ensemble, and the MAP notebooks do 400 bootstrap refits. Parallel work goes through
`joblib.Parallel(n_jobs=-1)` or `N_JOBS = 17` (one worker per parameter); the machine has 32 cores.
`plt.rcParams['text.usetex'] = False` deliberately — mathtext renders the labels without a LaTeX
install.

## The shared skeleton

Every notebook repeats sections 1–5 nearly verbatim. Copy them when starting a new one, and change
them in lockstep if a convention changes:

1. **Setup** — imports, `SYSTEM = 'Pb-Pb-2760'`, `IDF = 0` (Grad / 14-moment δf), `N_MODELS = 4`,
   `SEED = 0`, Okabe-Ito colours `C_RIDGE, C_RF, C_SVR, C_GP, C_MLP` that mean the same model in
   every plot of the series.
2. **`load_observables(path, idf)`** — flattens `(n_design, 4)` structured array into
   `(n_design, 123)` plus `names_data` like `'v22[10-20]'`.
3. Design parameters, prior ranges, TeX labels.
4. **`clean()`** — drops design points with non-finite or non-positive observables (failed hydro
   runs). Detected from the data rather than read from `nan_sets_by_deltaf` in
   `src/configurations.py`, because the bad set depends on `IDF`. Leaves ~493 train / ~98 test.
5. **Transforms** — `log` on the yield features (`dN*`, `dET*`, selected by
   `is_yield`), then `StandardScaler`; targets mapped to `[0,1]` by prior range via
   `to_unit` / `from_unit`.

Because targets are unit-scaled, **`PRIOR_SD = 1/sqrt(12) ≈ 0.289` is the no-information
baseline**: nRMSE near 0.289 or `R² ≈ 0` means the observables say nothing about that parameter.
Ridge is refit as the reference model in every later notebook, and `report(u_true, u_pred, title)`
returns the same per-parameter `R²` / nRMSE table throughout.

## The two groups of notebooks

**I–V: which estimator?** Each tests one hypothesis about why the previous one failed, on held-out
design points where the truth is known.

| file | model | mean R² |
|---|---|---|
| `20260831_inverse_linear_regression.ipynb` | OLS → ridge (`RidgeCV`) | 0.416 |
| `20260914_inverse_random_forest.ipynb` | random forest, one per parameter | 0.335 |
| `20260915_inverse_svr.ipynb` | ε-SVR, RBF | 0.396 |
| `20260915_inverse_gpr.ipynb` | GP, `lin + rbf + white` | 0.411 |
| `20260915_inverse_mlp.ipynb` | 20-seed `MLPRegressor` ensemble, width 1 | 0.435 |

The standing conclusion: 7 parameters (`Tswitch`, `trento_p`, `sigma_k`, `norm`, `nucleon_width`,
`tau_R`, `alpha`) are well recovered; the 10 controlling `η/s(T)`, `ζ/s(T)`, plus `dmin3` and
`shear_relax_time_factor` are not, and the GP's marginal-likelihood test attributes that to missing
information and degeneracy rather than to model class.

**VI–VIII: one real observable, with uncertainty.** `20260918_MAP_uncertainty_{ridge,mlp,gpr}.ipynb`
are the same notebook with the estimator swapped (`MODEL_TAG`, `MODEL_COLOUR` set in section 1);
keep their section numbering and plots aligned when editing one. They predict from
`MAP/Grad/Obs/obs_Pb-Pb-2760.dat` — 5000 events at the published MAP point — and:

* check the input is inside the design (per-feature percentiles + whitened distance in `N_PC = 10`
  PCs) before trusting any interval;
* build the uncertainty from three separate pieces — input statistical error (resample `x_map` with
  its `err` field), estimator error (400-fold nonparametric bootstrap over design points),
  irreducible error (10-fold CV residuals) — then form conformal intervals at 0.68 / 0.90;
* push the four shear parameters through `eta_over_s(T, ...)` to get `η/s(T)` with a band, whose
  headline result is that the *function* is far better determined (R² ≈ 0.57 at T ≈ 0.18 GeV) than
  any of its four parameters individually.

`MAP_PUB` is the answer key: **Table II** of [arXiv:2011.01430](https://arxiv.org/abs/2011.01430),
Grad column — not Table VI. Verify any table, figure or equation number against the paper source
before citing it; several nearby tables list the same parameters for other δf models. `PAPER_RANGES`
records the places where the paper's quoted prior ranges disagree with
`design_ranges_main_PbPb-2760.dat`; the design files are what the data was actually generated with.

## Conventions

* Filenames are `YYYYMMDD_topic.ipynb`, dated by when the work started, and the markdown title
  carries the roman numeral of its place in the series.
* Every new estimator is reported against ridge and against the prior-mean baseline, never in
  isolation.
* Claims in markdown cells are backed by a cell that computes them — e.g. the random-forest notebook
  checks that the `log` transform is a no-op for trees instead of asserting it. Preserve that when
  rewording.
