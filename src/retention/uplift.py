"""Uplift modelling on the Hillstrom randomised email experiment.

Question: whom should we contact? A churn/response model ranks people by how
likely they are to act; an uplift model ranks them by how much the contact
*changes* that likelihood. Only the second one is worth paying for.

Learners compared (all on the same GBM base learner):
  * response model   - P(y | treated, x) only; the common "propensity" mistake
  * S-learner        - one model with treatment as a feature
  * T-learner        - separate models for treated and control
  * X-learner        - Kunzel et al. 2019, imputed effects + propensity weighting
  * class transform  - Jaskowski & Jaroszewicz 2012 (z = y*w + (1-y)(1-w))
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklift.metrics import qini_auc_score, qini_curve, uplift_at_k, uplift_auc_score

from . import config as C
from .data import hillstrom_features, load_hillstrom


def _clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4,
                                          min_samples_leaf=100, random_state=C.RANDOM_STATE)


def _reg():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4,
                                         min_samples_leaf=100, random_state=C.RANDOM_STATE)


def response_model(X, y, w, X_new):
    m = _clf().fit(X[w == 1], y[w == 1])
    return m.predict_proba(X_new)[:, 1]


def s_learner(X, y, w, X_new):
    m = _clf().fit(np.column_stack([X, w]), y)
    p1 = m.predict_proba(np.column_stack([X_new, np.ones(len(X_new))]))[:, 1]
    p0 = m.predict_proba(np.column_stack([X_new, np.zeros(len(X_new))]))[:, 1]
    return p1 - p0


def t_learner(X, y, w, X_new):
    m1 = _clf().fit(X[w == 1], y[w == 1])
    m0 = _clf().fit(X[w == 0], y[w == 0])
    return m1.predict_proba(X_new)[:, 1] - m0.predict_proba(X_new)[:, 1]


def x_learner(X, y, w, X_new):
    m1 = _clf().fit(X[w == 1], y[w == 1])
    m0 = _clf().fit(X[w == 0], y[w == 0])
    # Stage 2: imputed individual effects, regressed on x within each arm.
    d1 = y[w == 1] - m0.predict_proba(X[w == 1])[:, 1]
    d0 = m1.predict_proba(X[w == 0])[:, 1] - y[w == 0]
    tau1 = _reg().fit(X[w == 1], d1).predict(X_new)
    tau0 = _reg().fit(X[w == 0], d0).predict(X_new)
    # Propensity is constant in a randomised trial; estimate it anyway for generality.
    g = _clf().fit(X, w).predict_proba(X_new)[:, 1]
    return g * tau0 + (1 - g) * tau1


def class_transformation(X, y, w, X_new):
    z = (y * w + (1 - y) * (1 - w)).astype(int)
    m = _clf().fit(X, z)
    return 2 * m.predict_proba(X_new)[:, 1] - 1


LEARNERS = {"response_model": response_model, "s_learner": s_learner, "t_learner": t_learner,
            "x_learner": x_learner, "class_transformation": class_transformation}


def uplift_by_decile(y, w, score, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "w": w, "s": score})
    df["decile"] = pd.qcut(df["s"].rank(method="first", ascending=False), bins, labels=range(1, bins + 1))
    g = df.groupby("decile", observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "treated_rate": g.apply(lambda d: d.loc[d.w == 1, "y"].mean()),
        "control_rate": g.apply(lambda d: d.loc[d.w == 0, "y"].mean()),
    })
    out["observed_uplift"] = out["treated_rate"] - out["control_rate"]
    return out


def run(save: bool = True) -> dict:
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_hillstrom("visit")
    feats = hillstrom_features(df)
    strat = df["treatment"].astype(str) + df["target"].astype(str)
    tr, te = train_test_split(df, test_size=0.3, stratify=strat, random_state=C.RANDOM_STATE)
    X_tr, y_tr, w_tr = tr[feats].to_numpy(float), tr["target"].to_numpy(), tr["treatment"].to_numpy()
    X_te, y_te, w_te = te[feats].to_numpy(float), te["target"].to_numpy(), te["treatment"].to_numpy()

    ate = float(y_te[w_te == 1].mean() - y_te[w_te == 0].mean())
    results, preds = {}, {}
    for name, fn in LEARNERS.items():
        s = fn(X_tr, y_tr, w_tr, X_te)
        preds[name] = s
        results[name] = {
            "qini_auc": float(qini_auc_score(y_te, s, w_te)),
            "uplift_auc": float(uplift_auc_score(y_te, s, w_te)),
            "uplift_at_30pct": float(uplift_at_k(y_te, s, w_te, strategy="overall", k=0.3)),
        }
        print(f"[uplift] {name:22s} Qini AUC {results[name]['qini_auc']:.4f}  "
              f"uplift@30% {results[name]['uplift_at_30pct']:.4f}")

    best = max((k for k in results if k != "response_model"), key=lambda k: results[k]["qini_auc"])
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in ["response_model", best]:
        x, q = qini_curve(y_te, preds[name], w_te)
        ax.plot(x / len(y_te) * 100, q, label=f"{name} (Qini AUC {results[name]['qini_auc']:.3f})")
    x, q = qini_curve(y_te, np.random.default_rng(0).random(len(y_te)), w_te)
    ax.plot([0, 100], [0, q[-1]], "k--", lw=0.8, label="random targeting")
    ax.set(xlabel="% of customers contacted", ylabel="Incremental visits (Qini)")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Qini curve: uplift model vs response model (holdout)")
    fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "qini_curve.png", dpi=130); plt.close(fig)

    deciles = uplift_by_decile(y_te, w_te, preds[best])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(deciles.index.astype(int), deciles["observed_uplift"] * 100, color="#264653")
    ax.axhline(ate * 100, color="#e76f51", ls="--", label=f"average effect {ate*100:.1f} pp")
    ax.set(xlabel=f"Decile of predicted uplift ({best}), 1 = highest", ylabel="Observed uplift (pp)",
           title="Does the model find the persuadable customers?")
    ax.legend(); fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "uplift_deciles.png", dpi=130); plt.close(fig)

    metrics = {"average_treatment_effect_visit": ate, "learners": results, "best_learner": best,
               "best_learner_deciles": deciles.reset_index().astype({"decile": int}).to_dict("records")}
    if save:
        (C.REPORTS_DIR / "uplift_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run()
