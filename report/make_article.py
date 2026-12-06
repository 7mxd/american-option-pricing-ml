"""
Render the comparison article: tables and charts only.

Run from the repository root, in this order:
    python report/make_figures.py
    python report/make_article.py
    pdflatex -output-directory=report report/article.tex

Every number is read from results/ at build time, so nothing here is typed by hand.
"""

from __future__ import annotations
from pathlib import Path
from make_figures import FIGURES, label, load_all

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "article.tex"

PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{float}
\usepackage[hidelinks]{hyperref}
\graphicspath{{./}{../}}

\title{American Option Pricing: Comparison of Models}
\author{}
\date{\today}

\begin{document}
\maketitle
"""

# Charts in the order they appear, with a one-line caption each.
CHARTS = [
    ("compare-accuracy", "Test error by model (log scale). Lower is better."),
    ("compare-error-cdf", "Share of test points below each error. "
                          "Further left is better."),
    ("compare-by-premium", "Typical error by size of the early-exercise premium."),
    ("compare-by-input", "Typical error across four of the inputs."),
    ("compare-cost", "Error against fit time. Lower left is better."),
]


def bootstrap_ci(rs: list[dict], y: np.ndarray, draws: int = 1000, seed: int = 0):
    """95% range of each model's test error, from resampling the test rows."""
    rng = np.random.default_rng(seed)
    have = [r for r in rs if r["pred"] is not None]
    samples = {r["method"]: [] for r in have}
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        for r in have:
            e = r["pred"][idx] - y[idx]
            samples[r["method"]].append(np.linalg.norm(e) / np.linalg.norm(y[idx]))
    return {k: (np.quantile(v, 0.025), np.quantile(v, 0.975)) for k, v in samples.items()}


def table(header: list[str], rows: list[list[str]], caption: str) -> str:
    cols = "l" + "r" * (len(header) - 1)
    lines = [r"\begin{table}[H]", r"  \centering", rf"  \begin{{tabular}}{{{cols}}}",
             r"    \toprule", "    " + " & ".join(header) + r" \\", r"    \midrule"]
    lines += ["    " + " & ".join(row) + r" \\" for row in rows]
    lines += [r"    \bottomrule", r"  \end{tabular}", rf"  \caption{{{caption}}}",
              r"\end{table}", ""]
    return "\n".join(lines)


def num(v, fmt="{:.4f}", bold=False) -> str:
    if v is None:
        return "---"
    s = fmt.format(v)
    return rf"\textbf{{{s}}}" if bold else s


def accuracy_table(rs, ranges) -> str:
    l2 = [r["metrics"].get("test_rel_l2") for r in rs]
    mae = [r["metrics"].get("test_rel_mae") for r in rs]
    best_l2 = min(v for v in l2 if v is not None)
    best_mae = min((v for v in mae if v is not None), default=None)
    rows = []
    for r, a, b in zip(rs, l2, mae):
        rng = ranges.get(r["method"])
        rows.append([label(r["method"]), num(a, bold=a == best_l2),
                     "---" if rng is None else f"{rng[0]:.4f}--{rng[1]:.4f}",
                     num(b, bold=b is not None and b == best_mae)])
    return table(["Model", r"Error ($L_2$)", "95\\% range", "Error (MAE)"], rows,
                 "Relative error on the test set. Lower is better; best in bold.")


def tail_table(rs, y) -> str:
    rows = []
    for r in rs:
        if r["pred"] is None:
            continue
        e = np.abs(r["pred"] - y)
        q = np.quantile(e, [0.5, 0.95, 0.99])
        rows.append([label(r["method"])] + [f"{v:.4f}" for v in (*q, e.max())])
    return table(["Model", "Typical", "95\\% below", "99\\% below", "Worst"], rows,
                 "Size of the price error on test points, in price units.")


def cost_table(rs) -> str:
    rows = []
    for r in rs:
        c = r.get("cost") or {}
        n = c.get("n_params")
        rows.append([label(r["method"]),
                     "---" if n is None else f"{n:,}".replace(",", r"\,"),
                     num(c.get("fit_seconds"), "{:.1f}"),
                     num(c.get("peak_mem_gb"), "{:.1f}")])
    return table(["Model", "Parameters", "Fit time (s)", "Memory (GB)"], rows,
                 "Cost of training each model once, on one machine.")


def intro(rs) -> str:
    d = rs[0]["data"]
    n_train = f"{d['n_train']:,}".replace(",", r"\,")
    n_test = f"{d['n_test']:,}".replace(",", r"\,")
    return (rf"Every model was trained on the same {n_train} rows and tested on "
            rf"the same {n_test} rows it never saw. Error is the gap between "
            r"predicted and true price, as a share of the true price." + "\n")


def figure(name: str, caption: str) -> str:
    return "\n".join([r"\begin{figure}[H]", r"  \centering",
                      rf"  \includegraphics[width=\linewidth]{{figures/{name}.pdf}}",
                      rf"  \caption{{{caption}}}", r"\end{figure}", ""])


def main() -> None:
    from data_setup import testY

    rs = load_all()
    if not rs:
        raise SystemExit("No results in results/. Run a model notebook first.")
    parts = [PREAMBLE, intro(rs),
             r"\section*{Tables}", accuracy_table(rs, bootstrap_ci(rs, testY)),
             tail_table(rs, testY), cost_table(rs),
             r"\clearpage", r"\section*{Charts}"]
    parts += [figure(n, c) for n, c in CHARTS if (FIGURES / f"{n}.pdf").is_file()]
    parts += [r"\end{document}", ""]
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {OUT.relative_to(HERE.parent)}  ({len(rs)} models)")


if __name__ == "__main__":
    main()
