"""The golden results (`golden_cases.py`) are reproduced within `RTOL`, as `difference` measures it."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Tests.golden_cases import CASES, GOLDEN_DIR, PER_LINE, RTOL, difference

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("case", CASES)
def test_golden(case):
    with np.load(GOLDEN_DIR / f"{case}.npz") as stored:
        golden = {name: stored[name] for name in stored.files if name != "provenance"}
    arrays = CASES[case]()
    assert arrays.keys() == golden.keys()
    differences = {name: difference(name, arrays[name], golden[name]) for name in golden}
    print(f"{case}: " + ", ".join(f"{k} {v:.1e}" for k, v in differences.items()))
    # every array that differs is listed, in the order input, state, result
    changed = {name: f"{d:.1e}" for name, d in differences.items() if not d <= RTOL}
    assert not changed, f"{case} differs from its golden result by more than {RTOL:g}: {changed}"


def test_every_golden_file_has_a_case():
    assert {path.stem for path in GOLDEN_DIR.glob("*.npz")} == set(CASES)


def test_difference_measures():
    golden = np.array([0.0, 1.0e-6, 2.0])
    assert difference("state_x", golden, golden) == 0.0
    assert difference("state_x", golden * (1.0 + 1.0e-8), golden) == pytest.approx(1.0e-8, rel=1e-6)
    assert difference("state_x", golden + [1.0e-30, 0.0, 0.0], golden) == np.inf
    assert difference("result_ta", golden + [2.0e-8, 0.0, 0.0], golden) == pytest.approx(1.0e-8)
    # several spectra: each is measured against its own peak
    spectra = np.array([[0.0, 1.0], [0.0, 1.0e-6]])
    assert difference("result_ta", spectra + [[0.0, 0.0], [1.0e-14, 0.0]], spectra) == pytest.approx(1.0e-8)
    with pytest.raises(AssertionError, match="dtype"):
        difference("state_x", golden.astype(np.float32), golden)
    with pytest.raises(AssertionError, match="shape"):
        difference("state_x", golden[:2], golden)
    with pytest.raises(AssertionError, match="non-finite"):
        difference("state_x", golden * np.nan, golden)


@pytest.mark.parametrize("name", sorted(PER_LINE))
def test_per_line_arrays_are_measured_per_line_and_per_entry(name):
    golden = np.array([[1.0, 1.0e-6], [1.0e-11, 1.0e-17]])     # (cell, line): peaks 1 and 1e-6

    def changed(cell, line, factor):
        value = golden.copy()
        value[cell, line] *= 1.0 + factor
        return difference(name, value, golden)

    assert difference(name, golden, golden) == 0.0
    # near the peak of either line: 1e-10 of that line's own peak
    assert changed(0, 0, 1.0e-8) == pytest.approx(1.0e-8, rel=1.0e-6)
    assert changed(0, 1, 1.0e-8) == pytest.approx(1.0e-8, rel=1.0e-6)
    # far below the peak: round-off passes, a relative change above 1e-6 does not
    assert changed(1, 0, 2.0e-8) < RTOL
    assert changed(1, 1, 0.9e-6) < RTOL < changed(1, 1, 1.1e-6)
    zero = np.array([[1.0], [0.0]])
    assert difference(name, zero + [[0.0], [1.0e-30]], zero) == np.inf
