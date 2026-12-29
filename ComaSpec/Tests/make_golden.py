"""Write the golden results of `golden_cases.py`.

    python -m ComaSpec.Tests.make_golden                 # cases without a file yet
    python -m ComaSpec.Tests.make_golden CASE --force    # replace one

An existing file is kept unless `--force` is given: read
``data/golden/README.md`` before replacing one.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy

import ComaSpec
from ComaSpec.Tests.golden_cases import CASES, GOLDEN_DIR, ITERATION_TOLERANCE


def git(*args):
    root = Path(__file__).resolve().parents[2]
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                          text=True).stdout.strip()


def provenance():
    source = ["--", "ComaSpec", "examples/papers/Lee2011_67P/lee2011.py", ":!ComaSpec/Tests",
              ":!*.md"]
    cases = ["--", "ComaSpec/Tests/golden_cases.py"]
    if git("status", "--porcelain", *source) or git("status", "--porcelain", *cases):
        raise SystemExit("the model code or golden_cases.py has uncommitted changes: "
                         "commit them first")
    return {"version": ComaSpec.__version__,
            "model_commit": git("log", "-1", "--format=%H", *source),
            "cases_commit": git("log", "-1", "--format=%H", *cases),
            "iteration_tolerance": ITERATION_TOLERANCE,
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "platform": f"{platform.system()} {platform.machine()}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", help=f"default: all of {', '.join(CASES)}")
    parser.add_argument("--force", action="store_true", help="replace existing files")
    args = parser.parse_args()
    unknown = set(args.cases) - set(CASES)
    if unknown:
        parser.error(f"unknown cases {sorted(unknown)}; have {list(CASES)}")
    if args.force and not args.cases:
        parser.error("--force needs the names of the cases to replace")

    info = provenance()
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for name in args.cases or CASES:
        path = GOLDEN_DIR / f"{name}.npz"
        if path.exists() and not args.force:
            print(f"{name}: kept")
            continue
        np.savez_compressed(path, provenance=json.dumps(info), **CASES[name]())
        print(f"{name}: written, {path.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
