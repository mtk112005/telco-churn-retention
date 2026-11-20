import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retention import config as C  # noqa: E402
from retention.data import load_telco, model_frame  # noqa: E402
from retention.policy import realised_profit  # noqa: E402
from retention.uplift import t_learner, x_learner  # noqa: E402


@pytest.fixture(scope="module")
def telco():
    return load_telco()


def test_total_charges_numeric_and_complete(telco):
    assert telco["Total Charges"].dtype.kind == "f"
    assert telco["Total Charges"].isna().sum() == 0


def test_no_leakage_columns_in_features(telco):
    X = model_frame(telco)
    for col in C.LEAKAGE_COLS + [C.EVENT_COL, C.ID_COL, "CLTV"]:
        assert col not in X.columns


def test_engineered_features(telco):
    X = model_frame(telco)
    assert X["n_addon_services"].between(0, 6).all()
    assert set(X["is_new_customer"].unique()) <= {0, 1}


def test_uplift_learners_recover_known_effect():
    # Treatment helps only when x0 > 0: true uplift 0.3 vs 0.
    rng = np.random.default_rng(0)
    n = 8000
    X = rng.normal(size=(n, 3))
    w = rng.integers(0, 2, n)
    p = 0.2 + 0.3 * w * (X[:, 0] > 0)
    y = (rng.random(n) < p).astype(int)
    for learner in (t_learner, x_learner):
        tau = learner(X, y, w, X)
        assert tau[X[:, 0] > 0].mean() - tau[X[:, 0] <= 0].mean() > 0.15


def test_realised_profit_math():
    df = pd.DataFrame({"Monthly Charges": [100.0, 100.0], "exp_months_24": [10.0, 10.0],
                       C.EVENT_COL: [1, 0]})
    curve = realised_profit(df, np.array([0, 1]), save_rate=0.5, cost=10, margin=0.5)
    # churner: 1*0.5*(100*10*0.5) - 10 = 240 ; non-churner: -10
    assert curve.tolist() == [0.0, 240.0, 230.0]
