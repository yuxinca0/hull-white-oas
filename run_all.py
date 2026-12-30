"""Rebuild the results.

  python run_all.py            headline results: curve input, OAS, spreads, duration, price from comparable bonds
  python run_all.py --all      every file in results/ and figures/, including the checks in scripts/checks/
  python run_all.py --mbs      the agency MBS results; needs the licensed inputs in private/mbs/
  python run_all.py --check    recompute the headline results, compare them with the files in results/ and put the
                               stored files back; exits with an error if a value differs (add --all or --mbs for those files)

Comparison: relative tolerance 1e-3 or absolute 2e-4, whichever is larger; run times are ignored.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUTPUTS = ("results", "figures", "data/processed")
RTOL, ATOL = 1e-3, 2e-4
IGNORE = {"seconds"}

HEADLINE = [
    "scripts/load_par_yields.py",
    "scripts/run_callable.py",
    "scripts/duration_comparison.py",
    "scripts/pricing_analysis.py",
    "scripts/make_figures.py spread",
]
# In this order: several checks read files written by the scripts above them.
EVERYTHING = [
    "scripts/load_par_yields.py",
    "scripts/run_callable.py",
    "scripts/duration_comparison.py",
    "scripts/peer_oas.py",
    "scripts/investor_analysis.py",
    "scripts/pricing_analysis.py",
    "scripts/checks/compare_interpolation.py",
    "scripts/checks/compare_interpolation.py --cutoffs 2 5",
    "scripts/checks/compare_short_end.py",
    "scripts/checks/mean_reversion.py",
    "scripts/checks/oas_error_budget.py",
    "scripts/checks/calibration_alternatives.py",
    "scripts/checks/pde_checks.py",
    "scripts/checks/oas_checks.py",
    "scripts/checks/hedge_checks.py",
    "scripts/checks/comparables_checks.py",
    "scripts/make_figures.py",
]

MBS = ["scripts/run_mbs.py", "scripts/checks/mbs_checks.py"]


def run(commands: list[str]) -> None:
    for command in commands:
        start = time.perf_counter()
        print(f"{command} ...", flush=True)
        subprocess.run([sys.executable, *command.split()], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        print(f"    done in {time.perf_counter() - start:.0f} s", flush=True)


def differences(stored: Path, new: Path) -> list[str]:
    """Columns of one CSV file whose values differ by more than the tolerance."""
    a, b = pd.read_csv(stored), pd.read_csv(new)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return ["different rows or columns"]
    out = []
    for c in a.columns.difference(IGNORE):
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            same = np.isclose(b[c].astype(float), a[c].astype(float), rtol=RTOL, atol=ATOL, equal_nan=True)
        else:
            same = (a[c].fillna("").astype(str) == b[c].fillna("").astype(str)).to_numpy(dtype=bool)
        if not same.all():
            i = int(np.argmin(same))
            out.append(f"{c}, row {i + 1}: stored {a[c][i]}, now {b[c][i]}")
    return out


def check(commands: list[str]) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        for d in OUTPUTS:
            shutil.copytree(ROOT / d, Path(tmp) / d)
        try:
            run(commands)
            files = sorted(p.name for p in (Path(tmp) / "results").glob("*.csv"))
            found = {f: differences(Path(tmp) / "results" / f, ROOT / "results" / f) for f in files}
        finally:
            for d in OUTPUTS:
                shutil.copytree(Path(tmp) / d, ROOT / d, dirs_exist_ok=True)
    bad = {f: d for f, d in found.items() if d}
    for f, d in bad.items():
        print(f"{f}\n    " + "\n    ".join(d))
    print(f"{len(files) - len(bad)} of {len(files)} files in results/ agree with this run or were not part of it")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="also run the checks and draw every figure")
    parser.add_argument("--mbs", action="store_true", help="agency MBS results only; needs private/mbs/")
    parser.add_argument("--check", action="store_true", help="compare with the stored results instead of replacing them")
    args = parser.parse_args()
    commands = MBS if args.mbs else EVERYTHING if args.all else HEADLINE
    if args.check:
        return check(commands)
    run(commands)
    return 0


if __name__ == "__main__":
    sys.exit(main())
