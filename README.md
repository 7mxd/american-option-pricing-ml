# American Option Pricing with Alternatives to Deep Neural Networks

Applying the function-approximation methods from
[altnnpub](https://github.com/piterbarg/altnnpub), the reference implementation
for Antonov & Piterbarg's work on alternatives to deep neural networks, to
American option pricing on real market data.

**Inputs:** asset price, maturity, rate, dividend, implied volatility, and the
European option price.
**Target:** the American option price.

> **This repository cannot be run as-is.** `data_ML.csv` is proprietary and is not
> included. See [Data](#data).

## Status

Work in progress. The goal is to apply all four methods from the reference
implementation and compare them on identical data.

| method | status |
|---|---|
| gSS, one-dimensional | ✅ complete (`onedim_gss.ipynb`) |
| fTT, via alternating least squares | ✅ complete (`ftt_als.ipynb`) |
| gSS, multi-dimensional | ✅ complete (`multidim_gss.ipynb`) |
| ReLU deep neural network | ⬜ not started |

Each method is added to the repository once it is finished, so the three
completed ones are the only notebooks here.

The headline numbers for all three are below. `report/article.pdf` compares them
side by side.

## Results so far

**No baseline has been computed yet, so the numbers below cannot be interpreted
on their own.** The European option price is itself a strong predictor of the
American price; the two are very highly correlated. An unknown share of the
accuracy comes from that input rather than from the method. Baselines are
deferred to the cross-method comparison, and until then this is an internal
checkpoint, not a claim about how well any method works.

All three methods use the same 70,318-row training set and the same 30,137-row
held-out test set, so they are comparable to each other even while none is
comparable to a baseline.

| method | test relative L2 | test relative MAE | one fit |
|---|---|---|---|
| gSS, one-dimensional | 0.0032 | 0.0017 | about 2 min, about 14 GB |
| fTT via ALS | 0.0054 | 0.0031 | about 7 s, about 1.4 GB |
| gSS, multi-dimensional | 0.0037 | 0.0019 | about 10 min, about 15 GB |

### gSS, one-dimensional

| model | split | relative L2 | relative MAE |
|---|---|---|---|
| dense, 5,000 nodes | test | 0.0032 | 0.0017 |
| dense, 5,000 nodes | train | 0.0027 | 0.0016 |
| fit, 1,000 nodes | train | 0.0050 | 0.0030 |

where relative L2 is `norm(pred - actual) / norm(actual)` and relative MAE is
`mean(abs(pred - actual)) / rms(actual)`.

The first two rows come from the **same** model, so the gap between them
measures generalisation directly. It is small, and shows no sign of overfitting.
The third row is a different, smaller approximation and is not comparable to the
other two: the algorithm fits at 1,000 nodes and then enriches to 5,000 for
evaluation, refitting the outer weights on the enriched basis.

The residuals are not symmetric. A small fraction of test points is under-priced
by substantially more than the typical error, with very few mispriced by as much
in the other direction. See the residual plot at the end of `onedim_gss.ipynb`.

Configuration, selected by a `sim_range` × `nnodes` grid search:

| parameter | value |
|---|---|
| `sim_range` | 4 |
| `nnodes` (fit model) | 1000 |
| dense test model nodes | 5000 (`max_nodes_mult=5`) |
| kernel scale | 1.98, from a bounded search on the training set. The frequency bounds, not the scale, are rescaled for the enriched basis |
| `l2_regularizer` (Ridge alpha) | 1e-6 |
| dtype | float64 |

### fTT via alternating least squares

| split | relative L2 | relative MAE |
|---|---|---|
| test | 0.0054 | 0.0031 |
| train | 0.0049 | 0.0030 |

Both rows come from the same tensor train cores, so the gap between them
measures generalisation directly and there is no counterpart to the gSS
fit-versus-dense distinction above. The gap is small.

Configuration, selected on a validation slice held out of the training set:

| parameter | value |
|---|---|
| `sim_range` | 4 |
| `nnodes` (per dimension) | 16 |
| `tt_flat_rank` | 5 |
| `scale_mult` | 3.0 |
| `n_iter` (ALS sweeps) | 20 |
| `learning_rate` (over-relaxation) | 1.25 |
| `ridge_alpha` | 2.56e-8 |
| dtype | float64 |

This keeps the TT rank of 5 that Antonov and Piterbarg use for every fTT run
they report. The one substantive departure is the sweep count: their
configurations stop at 15 and this data needs about 20 to converge, which is
worth roughly a factor of three in error. Raising the rank instead reaches
0.0028 on test and overtakes gSS, but at 12,992 parameters against 1,760, so
that is a different model rather than a better-tuned version of theirs.

### Which is more accurate

gSS, at these settings, by 0.0032 to 0.0054 on test. That ordering matches the
authors' own published results, where gSS had the lower error on both of the
option-pricing functions in their test set.

One caveat belongs with that comparison. The two methods were not tuned by the
same protocol. The fTT settings were chosen on a validation slice held out of
the training set, and the gSS kernel scale by scoring candidates on the
training set itself. Neither method saw the test set, but the protocols
differ, so read the gap as indicative rather than exact.

Multi-dimensional gSS lands between the two, at 0.0037 on test. That also
matches the authors, who found it similar to one-dimensional gSS but much
slower. Its settings were not tuned on this data: 250 nodes was set by memory,
and the Adam settings (100 epochs, learning rate 0.1) are the authors'
defaults.

## Layout

| file | purpose |
|---|---|
| `data_setup.py` | loads the data and builds the train/test split and scaler. Every notebook imports it, so all methods are evaluated on identical data. |
| `onedim_gss.ipynb` | gSS, one-dimensional |
| `ftt_als.ipynb` | fTT, via alternating least squares |
| `multidim_gss.ipynb` | gSS, multi-dimensional (hidim) |
| `results/*.json` | metrics and configuration, written by each notebook |
| `nnu/`, `tf_lbfgs/` | the altnnpub source, modified. See [Method credit](#method-credit) |
| `requirements.txt` | pinned dependencies. See [Setup](#setup) |
| `report/make_figures.py` | comparison charts, written to `figures/compare-*.pdf` |
| `report/make_article.py` | renders the comparison article from `results/` |
| `build.py` | runs the notebooks, then the charts, article and PDF, in one go |

## Running

### Setup

Use Python 3.10 to 3.13; TensorFlow 2.22 has no build for newer versions.
Create a virtual environment in the repository root and install the pinned
dependencies:

```
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then select that environment as the notebook kernel.

### Notebooks

Open a method notebook and run it. Each imports `data_setup` and is independent
of the others.

**float64 is required.** Each notebook sets it with
`keras.config.set_floatx("float64")` before building any layer. The outer
regression solves normal equations whose Gram matrix is numerically singular,
with smallest eigenvalue around `-1.4e-9`, and float32 is not precise enough to
make that solve stable.

### Memory

This section is about the two gSS notebooks, `onedim_gss.ipynb` and
`multidim_gss.ipynb`. Both side-load the training set, so both need
`batch_size=nsamples` and both run close to 15 GB. `ftt_als.ipynb` builds no
Keras model and holds a plain list of NumPy cores, so it peaks at a few hundred
MB and its cells can be re-run freely.

At `nnodes = 1000` the gSS kernel layer materialises `[rows, nnodes, ndim]`
float64 grids, so a full-training-set pass allocates about 3.1 GiB per buffer,
and peak process memory reaches roughly 14 GB. Budget accordingly.
`multidim_gss.ipynb` uses 250 nodes for this reason: with 1,500 trainable
scales the run already peaks at about 15 GB at 250 nodes, so the node count was
set by memory, not tuned.

Three places in `onedim_gss.ipynb` control this. None should be changed casually:

| where | what | why |
|---|---|---|
| cells 16, 18 | `batch_size=nsamples` | The `xpts` layer side-loads the whole training set and ignores its input, so a *smaller* batch recomputes the full output per chunk and concatenates, giving wrong results and more memory rather than less. |
| cell 11 | chunked gradient | A `GradientTape` retains every intermediate for the backward pass, so the single-shot version exhausts memory at this node count. Accumulating squared gradients per chunk is exact, since `norm(g, axis=0)` is a per-column L2 over samples. |
| cells 23, 26 | `max_nodes_mult`, `regr_batch_size` | Cap and block the dense test model. Both trade time for peak allocation; neither changes results. |

Memory is not returned to the operating system when a cell finishes, because the
allocator pools it, so restarting the kernel is the only way to reclaim it. This
is expected, not a leak: the footprint reaches a high-water mark and stays flat.

## Report

`report/make_figures.py` draws the comparison charts and `report/make_article.py`
renders the comparison article, both from `results/*.json` (metrics) and
`results/preds/*.npy` (test predictions). Run from the repository root:

```
python report/make_figures.py
python report/make_article.py
pdflatex -output-directory=report report/article.tex
```

Or run everything at once, notebooks included (about 15 minutes, needs about 15 GB of RAM):

    python build.py                    # all notebooks, then the PDF
    python build.py --only ftt_als     # one notebook, then the PDF
    python build.py --report-only      # no notebooks

A TeX distribution is required; on Windows, `winget install MiKTeX.MiKTeX`; on
macOS, `brew install --cask mactex-no-gui`.

`report/article.pdf`, `results/*.json` and `figures/*.pdf` are committed, because
without `data_ML.csv` nobody can regenerate them. The predictions in
`results/preds/` and the LaTeX build artifacts (`.aux`, `.log`, `.out`) are not.

## Data

`data_ML.csv` is **not** included in this repository and is not publicly
available. Without it, nothing here can be reproduced.

Columns: `asset_price`, `maturity`, `rate`, `div`, `ivol`, `european_op`,
`american_op`. Place a copy in the repository root, next to the notebooks.

## Method credit

`nnu/` and `tf_lbfgs/` are adapted from
[altnnpub](https://github.com/piterbarg/altnnpub) (MIT License, © 2021 Alexandre
Antonov, Vladimir V. Piterbarg). See `LICENSE-altnnpub.txt`. This repository
applies that reference implementation to a new dataset.

The upstream source is **modified**, not vendored as-is:

| file | change |
|---|---|
| both | migrated from Keras 2 to Keras 3 |
| `gss_model_factory.py` | `tf.linalg.eye` inherits the operand dtype, for the float64 solve |
| `gss_model_factory.py` | `Ridge` honours `l2_regularizer` instead of a hardcoded `1e-8` that ignored the caller |
| `gss_model_factory.py` | added `max_nodes_mult` and `regr_batch_size` to bound the dense test model's memory |
| `gss_model_factory.py` | dropped redundant `input_dim` from layer constructors |
| `gss_model_factory.py` | outer weights use `coef_.reshape(-1, 1)` instead of `coef_.T`, because newer scikit-learn returns a 1-D `coef_` for a single target |
| `gss_layer.py` | removed a dead full-size `tf.tile` in `ProdKernelLayer.call` |
