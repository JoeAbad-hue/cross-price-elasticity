import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from elasticity.model import elasticity_matrix, naive_own, prepare, source_of_volume  # noqa: E402
from elasticity.simulate import BRANDS, TRUE_E, simulate  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return prepare(simulate(n_stores=30, n_weeks=80, seed=5))


def test_panel_shape(data):
    assert len(data) == 30 * 80 * 3
    assert set(data.brand) == set(BRANDS)
    assert (data.price > 0).all()


def test_full_model_recovers_truth(data):
    E, lo, hi = elasticity_matrix(data)
    assert np.abs(E.values - TRUE_E.values).max() < 0.2
    assert (np.diag(E) < 0).all()
    assert (E.values[~np.eye(3, dtype=bool)] > 0).all()  # substitutes


def test_naive_model_overstates_sensitivity(data):
    # feature ads run with price cuts, so own-price-only regressions are biased
    assert (naive_own(data) < np.diag(TRUE_E) - 0.5).all()


def test_source_of_volume_signs():
    base = pd.Series(1000.0, index=BRANDS)
    sov = source_of_volume(TRUE_E, base, "tropicana", -0.10)
    assert sov.loc["tropicana", "change"] > 0
    assert (sov.loc[["minute.maid", "dominicks"], "change"] < 0).all()
    assert sov.loc["tropicana", "change"] == pytest.approx(1000 * (0.9 ** -2.6 - 1))
