"""
Comparison charts for the article.

Run from the repository root:
    python report/make_figures.py

Reads results/*.json and results/preds/*.npy.
Writes figures/compare-*.pdf. A method without a predictions file still
appears in the charts that only need its JSON (accuracy, cost).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")  # write files only, never open a window

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so `import data_setup` works from report/
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
FIGURES = ROOT / "figures"

# Order in every chart and table. 
# Unknown methods are added at the end.
ORDER = ["onedim_gss", "ftt_als", "multidim_gss", "relu_dnn"]
LABELS = {
    "onedim_gss": "1-D gSS",
    "ftt_als": "fTT (ALS)",
    "multidim_gss": "multi-D gSS",
    "relu_dnn": "ReLU deep network",
}
# One fixed colour per method, the same in every chart.
COLOURS = {
    "onedim_gss": "#1f77b4",
    "ftt_als": "#d62728",
    "multidim_gss": "#2ca02c",
    "relu_dnn": "#9467bd",
}
N_LISTED = len(COLOURS)  # models with a fixed colour above


def label(key: str) -> str:
    return LABELS.get(key, key.replace("_", " "))


# Colours handed out, in order, to models not listed in COLOURS above.
EXTRA_COLOURS = ["#ff7f0e", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]


def colour(key: str) -> str:
    if key not in COLOURS:
        n_new = len(COLOURS) - N_LISTED
        COLOURS[key] = EXTRA_COLOURS[n_new % len(EXTRA_COLOURS)]
    return COLOURS[key]


def load_all() -> list[dict]:
    """Every method's JSON, with its test predictions under "pred" (or None)."""
    found = {}
    for p in sorted(RESULTS.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        key = r.get("method", p.stem)
        pred_file = PREDS / f"{key}.npy"
        r["pred"] = np.load(pred_file) if pred_file.is_file() else None
        found[key] = r
    keys = [k for k in ORDER if k in found]
    keys += sorted(k for k in found if k not in ORDER)
    return [found[k] for k in keys]


def by_decile(x, abs_err, n: int = 10) -> pd.Series:
    """Median absolute error inside each decile of x (1 = smallest x)."""
    bins = pd.qcut(np.asarray(x), n, labels=False, duplicates="drop")
    return pd.Series(abs_err).groupby(bins).median().rename(lambda b: b + 1)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf")


def chart_accuracy(rs):
    keys = [r["method"] for r in rs]
    l2 = [r["metrics"].get("test_rel_l2", np.nan) for r in rs]
    mae = [r["metrics"].get("test_rel_mae", np.nan) for r in rs]
    x = np.arange(len(rs))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(x - 0.2, l2, 0.4, color=[colour(k) for k in keys], label="relative $L_2$")
    ax.bar(x + 0.2, mae, 0.4, color=[colour(k) for k in keys], alpha=0.5,
           hatch="//", label="relative MAE")
    ax.set_xticks(x, [label(k) for k in keys], rotation=20, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("test error (log scale)")
    ax.legend(frameon=False)
    save(fig, "compare-accuracy")


def chart_error_cdf(rs, y):
    rs = [r for r in rs if r["pred"] is not None]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for r in rs:
        e = np.sort(np.abs(r["pred"] - y))
        e = np.maximum(e, 1e-12)  # log axis cannot show an exact zero
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=colour(r["method"]),
                label=label(r["method"]))
    ax.set_xscale("log")
    ax.set_xlabel("absolute test error (log scale)")
    ax.set_ylabel("share of test points with smaller error")
    ax.legend(frameon=False)
    save(fig, "compare-error-cdf")


def chart_by_premium(rs, test, y):
    rs = [r for r in rs if r["pred"] is not None]
    if not rs:
        return
    premium = test["american_op"].to_numpy() - test["european_op"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for r in rs:
        med = by_decile(premium, np.abs(r["pred"] - y))
        ax.plot(med.index, med.values, marker="o", color=colour(r["method"]),
                label=label(r["method"]))
    ax.set_yscale("log")
    ax.set_xlabel("decile of early-exercise premium, American − European (1 = smallest)")
    ax.set_ylabel("median absolute error")
    ax.legend(frameon=False)
    save(fig, "compare-by-premium")


def chart_by_input(rs, test, y):
    rs = [r for r in rs if r["pred"] is not None]
    if not rs:
        return
    cols = [("maturity", "maturity"), ("ivol", "implied volatility"),
            ("rate", "rate"), ("div", "dividend")]
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5), sharey=True)
    for ax, (col, name) in zip(axes.flat, cols):
        for r in rs:
            med = by_decile(test[col].to_numpy(), np.abs(r["pred"] - y))
            ax.plot(med.index, med.values, marker=".", color=colour(r["method"]),
                    label=label(r["method"]))
        ax.set_yscale("log")
        ax.set_title(f"by decile of {name}", fontsize=10)
    axes[0, 0].set_ylabel("median absolute error")
    axes[1, 0].set_ylabel("median absolute error")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURES / "compare-by-input.pdf")
    plt.close(fig)
    print("wrote figures/compare-by-input.pdf")


def chart_cost(rs):
    # Only methods that report a positive fit time can sit on a log axis.
    rs = [r for r in rs if (r.get("cost") or {}).get("fit_seconds")]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for r in rs:
        c = r["cost"]
        size = 30 + 200 * np.log10(1 + c.get("n_params", 0)) / 4
        ax.scatter(c["fit_seconds"], r["metrics"]["test_rel_l2"], s=size,
                   color=colour(r["method"]), label=label(r["method"]))
        ax.annotate(f"{c.get('n_params', '?'):,} params",
                    (c["fit_seconds"], r["metrics"]["test_rel_l2"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("fit time, seconds (log scale)")
    ax.set_ylabel("test relative $L_2$ (log scale)")
    ax.legend(frameon=False)
    save(fig, "compare-cost")


def main() -> None:
    from data_setup import test, testY  # reads data_ML.csv from the current folder

    FIGURES.mkdir(exist_ok=True)
    rs = load_all()
    for r in rs:
        if r["pred"] is not None and len(r["pred"]) != len(testY):
            raise SystemExit(f"{r['method']}: {len(r['pred'])} predictions, "
                             f"expected {len(testY)}. Re-run its notebook.")
    chart_accuracy(rs)
    chart_error_cdf(rs, testY)
    chart_by_premium(rs, test, testY)
    chart_by_input(rs, test, testY)
    chart_cost(rs)


if __name__ == "__main__":
    main()
