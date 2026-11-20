"""Retention policy: who gets an offer, and is the campaign worth running?

For each holdout customer:
    value_if_saved = monthly_charge * expected_remaining_months(24m, Cox) * margin
    expected_gain  = p_churn * save_rate * value_if_saved - offer_cost

Strategies compared on *realised* holdout outcomes (only actual churners can be
saved; everyone contacted costs money):
    contact everyone | random | top by churn probability | top by expected gain
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import survival as S
from .classifier import xgb_model
from .data import load_telco, model_frame, train_test_ids
from sklearn.calibration import CalibratedClassifierCV


def score_holdout() -> pd.DataFrame:
    raw = load_telco()
    train = train_test_ids(raw)
    X, y = model_frame(raw), raw[C.EVENT_COL].to_numpy()
    clf = CalibratedClassifierCV(xgb_model(), method="isotonic", cv=5).fit(X[train], y[train])

    enc = S.prepare_dataset(raw)
    cox = S.build_model().fit(enc[train], duration_col=C.DURATION_COL, event_col=C.EVENT_COL)
    hold = raw[~train].copy()
    hold["p_churn"] = clf.predict_proba(X[~train])[:, 1]
    hold["exp_months_24"] = S.expected_remaining_months(
        cox, S.feature_frame(enc[~train]), hold[C.DURATION_COL].to_numpy(float))
    return hold


def realised_profit(df: pd.DataFrame, order: np.ndarray, save_rate: float, cost: float,
                    margin: float) -> np.ndarray:
    """Cumulative realised profit when contacting customers in the given order."""
    value = df["Monthly Charges"].to_numpy() * df["exp_months_24"].to_numpy() * margin
    gain = df[C.EVENT_COL].to_numpy() * save_rate * value - cost
    return np.concatenate([[0.0], np.cumsum(gain[order])])


def evaluate(hold: pd.DataFrame, save_rate=C.SAVE_RATE, cost=C.OFFER_COST, margin=C.MARGIN) -> dict:
    value = hold["Monthly Charges"] * hold["exp_months_24"] * margin
    hold = hold.assign(expected_gain=hold["p_churn"] * save_rate * value - cost)
    rng = np.random.default_rng(C.RANDOM_STATE)
    orders = {
        "random": rng.permutation(len(hold)),
        "churn_probability": np.argsort(-hold["p_churn"].to_numpy()),
        "expected_gain": np.argsort(-hold["expected_gain"].to_numpy()),
    }
    curves = {k: realised_profit(hold, o, save_rate, cost, margin) for k, o in orders.items()}
    planned_k = int((hold["expected_gain"] > 0).sum())
    out = {
        "assumptions": {"save_rate": save_rate, "offer_cost": cost, "margin": margin},
        "customers": len(hold),
        "contact_everyone_profit": float(curves["random"][-1]),
        "policy_contacts": planned_k,
        "policy_profit": float(curves["expected_gain"][planned_k]),
        "best_possible_k_by_strategy": {k: int(np.argmax(c)) for k, c in curves.items()},
        "max_profit_by_strategy": {k: float(c.max()) for k, c in curves.items()},
    }
    return out, curves, planned_k


def sensitivity(hold: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sr in [0.1, 0.2, 0.3, 0.4, 0.5]:
        for cost in [25, 50, 100]:
            r, _, _ = evaluate(hold, save_rate=sr, cost=cost)
            rows.append({"save_rate": sr, "offer_cost": cost, "contacts": r["policy_contacts"],
                         "policy_profit": round(r["policy_profit"]),
                         "contact_everyone_profit": round(r["contact_everyone_profit"])})
    return pd.DataFrame(rows)


def run(save: bool = True) -> dict:
    hold = score_holdout()
    result, curves, k = evaluate(hold)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    n = len(hold)
    for name, c in curves.items():
        ax.plot(np.arange(len(c)) / n * 100, c / 1000, label=name.replace("_", " "))
    ax.axvline(k / n * 100, color="grey", ls=":", label=f"policy: contact {k} ({k/n:.0%})")
    ax.axhline(0, color="black", lw=0.6)
    ax.set(xlabel="% of holdout customers contacted", ylabel="Realised profit ($000)",
           title=f"Retention campaign profit (save rate {C.SAVE_RATE:.0%}, offer ${C.OFFER_COST:.0f})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "profit_curve.png", dpi=130); plt.close(fig)

    sens = sensitivity(hold)
    result["sensitivity"] = sens.to_dict("records")
    if save:
        (C.REPORTS_DIR / "policy_metrics.json").write_text(json.dumps(result, indent=2))
        hold[[C.ID_COL, "p_churn", "exp_months_24", "Monthly Charges", C.EVENT_COL]].to_csv(
            C.REPORTS_DIR / "holdout_scores.csv", index=False)
    print(f"[policy] contact everyone: ${result['contact_everyone_profit']:,.0f} | "
          f"policy ({k} contacts): ${result['policy_profit']:,.0f}")
    print(sens.to_string(index=False))
    return result


if __name__ == "__main__":
    run()
