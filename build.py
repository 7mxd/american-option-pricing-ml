"""
Build everything: run the model notebooks, then the charts, the article and the PDF.

Run from the repository root:
    python build.py                    # all notebooks, then the PDF
    python build.py --only ftt_als     # one notebook (or several), then the PDF
    python build.py --report-only      # no notebooks, only charts + article + PDF

Each notebook runs in its own fresh kernel, top to bottom, and is saved with its
new outputs. If any step fails, the build stops there, so the PDF is never
rebuilt from half-finished results.
"""

from __future__ import annotations
from pathlib import Path

import argparse
import shutil 
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent

def run(step: str, cmd: list[str], quiet: bool = False) -> None:
    """Run one step from the repository root; stop the whole build if it fails."""
    print(f"\n=== {step}", flush=True)
    start = time.perf_counter()
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=quiet)
    if result.returncode != 0:
        if quiet:  # show only the end of the log, where the error is
            print("\n".join(result.stdout.splitlines()[-30:]))
        raise SystemExit(f"FAILED: {step}. Nothing after this step was run.")
    print(f"=== {step}: done in {time.perf_counter() - start:.0f} s", flush=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        help="run only these notebooks, e.g. --only ftt_als")
    parser.add_argument("--report-only", action="store_true",
                        help="skip the notebooks; rebuild charts, article and PDF")
    args = parser.parse_args()

    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        raise SystemExit("pdflatex not found. Install LaTeX (see README, Report).")

    if args.report_only:
        notebooks = []
    elif args.only:
        notebooks = [ROOT / f"{name.removesuffix('.ipynb')}.ipynb" for name in args.only]
        missing = [nb.name for nb in notebooks if not nb.is_file()]
        if missing:
            raise SystemExit(f"Notebook not found: {', '.join(missing)}")
    else:
        notebooks = sorted(ROOT.glob("*.ipynb"))  # every notebook in the root

    for nb in notebooks:
        run(f"notebook {nb.name}",
            [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
             "--inplace", "--ExecutePreprocessor.timeout=-1", nb.name])

    run("charts", [sys.executable, "report/make_figures.py"])
    run("article", [sys.executable, "report/make_article.py"])
    run("PDF", [pdflatex, "-interaction=nonstopmode", "-halt-on-error",
                "-output-directory=report", "report/article.tex"], quiet=True)
    print("\nAll done: report/article.pdf")


if __name__ == "__main__":
    main()
