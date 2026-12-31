# Contributing to ComaSpec

## Branches and pull requests

* Work on a branch from `main`, named by kind: `feat/…`, `fix/…`, `docs/…`,
  `examples/…`, `refactor/…`, `test/…`.
* **One pull request per topic.** Follow-ups on the same topic, including every
  review point, go into the same pull request rather than a new one. Before a pull
  request is opened, and again before it is merged, check that nobody still has an
  open point on it.
* A pull request says what changed, what was run to check it, and what was not
  checked. Reviewers name the commit they reviewed.
* The maintainer merges, by squash. CI (`.github/workflows/tests.yml`) must pass.
* The maintainer may push small changes that touch no code or results (typos,
  wording, a version number) straight to `main`; everything else, and everyone
  else, goes through a pull request.
* Commit messages, pull requests, reviews, code, notebooks and documents carry no
  signatures or "generated with" lines of AI tools. `Co-authored-by` lines for the
  people who wrote a change are welcome.

## Tests

```bash
pip install -e ".[dev]"
pytest                      # all tests, one at a time (several minutes)
pytest -n auto --dist worksteal  # all tests in parallel, as in CI
pytest ComaSpec/Tests/Unit  # unit tests only
pytest ComaSpec/Tests/Unit/test_photorates.py
```

* CI runs Python 3.9, 3.11 and 3.13. The package supports Python ≥ 3.9.
* Tests run in parallel in CI, so a test must not depend on another one or on their order.
  Most of the time goes into the golden cases (`Integration/test_golden.py`). In parallel
  runs, set `OPENBLAS_NUM_THREADS=1` so that the processes do not compete for the cores.
* Tests live in `ComaSpec/Tests/` (`Unit/`, `Integration/`, `Benchmarks/`, the
  last still empty). Select tests by directory: the pytest markers `unit`,
  `integration` and `benchmark` are defined in `pyproject.toml`, but most files do
  not carry them yet.
* Some tests skip unless an optional dependency or file is present, and say so
  (`pytest -rs`): the DISORT cross-check needs `pip install -e ".[disort]"` (with the
  default PyPI `torch`, not the CPU-only build); the methanol tests need the PSG
  file (18 MB), which the tests do not download: fetch it once with
  `python -c "from ComaSpec.Spectroscopy import Psg; Psg.path('ch3oh.txt')"`; one
  ALMA test needs the 4 Nov 2025 Band 6 image cube, which is not distributed, so it
  normally skips.
* Functions in `ComaSpec/Kernels/` follow the rules in the docstring of
  `ComaSpec/Utils/Backend.py`; `Unit/test_kernels.py` checks most of them.
* A new feature comes with tests, and a bug fix with a test that fails without it.

## Notebooks (`examples/`)

* Numbering and layout are described in [`examples/README.md`](examples/README.md).
  Add every new notebook there.
* Run a notebook from its own directory. It puts the repository root on
  `sys.path`, so the package need not be installed.
* **Before committing a notebook, restart the kernel and run all cells in order.**
  The committed outputs must be what the code in the notebook produces.
* Text and numbers in the markdown must match the printed outputs. A number quoted
  in a summary is printed by a cell above it.
* Long computations are cached next to the notebook and read back, with a
  `RECOMPUTE` switch to redo them, so the notebook itself runs in seconds to a few
  minutes.
* Timings that are reported are measured on one fixed machine, with the process
  pinned to idle cores and a fixed number of BLAS threads, and the notebook records
  the CPU, Python, NumPy and BLAS versions next to them. Do not mix absolute timings
  from different machines in one table; for speed-ups, name the machine.
* Data for a paper example goes in a `data/` folder beside it, with a `README.md`
  giving the source and a script that builds it from the raw data. Raw data and
  papers (`*.pdf`) are not committed.

## Bundled data (`ComaSpec/data/`)

Each folder has a `README.md` giving the source, the format and, where they
apply, the download date and how typed-in values were checked. Files are kept as the source gives them,
or, when typed from a paper, in a plain-text format described in that README
(see `photorates/README.md` for how to add a molecule).

## Releases

* The version is in `pyproject.toml` and `ComaSpec/__init__.py`; both change
  together.
* A release is tagged on `main` by the maintainer after CI passes, as an
  annotated tag `vX.Y.Z` whose message lists the pull requests it contains.
