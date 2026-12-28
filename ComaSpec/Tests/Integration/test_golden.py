"""The golden results (`golden_cases.py`) are reproduced to 1e-10."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Tests.golden_cases import CASES, GOLDEN_DIR, RTOL, difference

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
    with pytest.raises(AssertionError, match="shape"):
        difference("state_x", golden[:2], golden)
    with pytest.raises(AssertionError, match="non-finite"):
        difference("state_x", golden * np.nan, golden)
