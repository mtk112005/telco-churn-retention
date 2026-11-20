"""Churn classification: logistic baseline vs XGBoost, calibration and SHAP."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config as C
from .data import load_telco, model_frame, train_test_ids


def logistic_pipeline() -> Pipeline:
    num = C.NUMERIC_FEATURES + C.ENGINEERED_FEATURES
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), C.CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=0.5))])


def xgb_model() -> XGBClassifier:
    # Native categorical support: no one-hot needed, SHAP stays per original column.
    return XGBClassifier(
        n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
        enable_categorical=True, tree_method="hist", eval_metric="logloss",
        random_state=C.RANDOM_STATE,
    )


def top_decile_lift(y: np.ndarray, p: np.ndarray, frac: float = 0.1) -> float:
    k = max(1, int(len(p) * frac))
    top = np.argsort(-p)[:k]
    return float(y[top].mean() / y.mean())


def scores(y, p) -> dict:
    return {"roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "top_decile_lift": top_decile_lift(np.asarray(y), np.asarray(p))}


def plot_calibration(y, probs: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    for name, p in probs.items():
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
    ax.set(xlabel="Predicted churn probability", ylabel="Observed churn rate",
           title="Calibration on holdout")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_shap(model: XGBClassifier, X: pd.DataFrame) -> pd.Series:
    explainer = shap.TreeExplainer(model)
    sv = explainer(X)
    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.tight_layout(); plt.savefig(C.FIGURES_DIR / "shap_beeswarm.png", dpi=130); plt.close()
    return pd.Series(np.abs(sv.values).mean(0), index=X.columns).sort_values(ascending=False)


def run(save: bool = True) -> dict:
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_telco()
    X, y = model_frame(raw), raw[C.EVENT_COL].to_numpy()
    train = train_test_ids(raw)
    X_tr, X_te, y_tr, y_te = X[train], X[~train], y[train], y[~train]

    cv = StratifiedKFold(5, shuffle=True, random_state=C.RANDOM_STATE)
    cv_auc = {
        "logistic": cross_val_score(logistic_pipeline(), X_tr, y_tr, cv=cv, scoring="roc_auc"),
        "xgboost": cross_val_score(xgb_model(), X_tr, y_tr, cv=cv, scoring="roc_auc"),
    }

    logit = logistic_pipeline().fit(X_tr, y_tr)
    xgb = xgb_model().fit(X_tr, y_tr)
    # Isotonic calibration fitted with internal CV on the training set only.
    xgb_cal = CalibratedClassifierCV(xgb_model(), method="isotonic", cv=5).fit(X_tr, y_tr)

    probs = {"logistic": logit.predict_proba(X_te)[:, 1],
             "xgboost": xgb.predict_proba(X_te)[:, 1],
             "xgboost_calibrated": xgb_cal.predict_proba(X_te)[:, 1]}
    holdout = {k: scores(y_te, p) for k, p in probs.items()}
    plot_calibration(y_te, probs, C.FIGURES_DIR / "calibration.png")
    importance = plot_shap(xgb, X_te)

    metrics = {
        "cv_roc_auc": {k: {"mean": float(v.mean()), "std": float(v.std())} for k, v in cv_auc.items()},
        "holdout": holdout,
        "holdout_churn_rate": float(y_te.mean()),
        "shap_mean_abs_top10": {k: float(v) for k, v in importance.head(10).items()},
        "excluded_leakage_columns": C.LEAKAGE_COLS,
    }
    if save:
        joblib.dump({"model": xgb_cal, "explain_model": xgb, "features": list(X.columns),
                     "categories": {c: list(X[c].cat.categories) for c in C.CATEGORICAL_FEATURES}},
                    C.MODELS_DIR / "churn_classifier.pkl")
        (C.REPORTS_DIR / "classifier_metrics.json").write_text(json.dumps(metrics, indent=2))
    for k, v in holdout.items():
        print(f"[classifier] {k:20s} AUC {v['roc_auc']:.3f}  PR-AUC {v['pr_auc']:.3f}  "
              f"Brier {v['brier']:.3f}  lift@10% {v['top_decile_lift']:.2f}")
    return metrics


if __name__ == "__main__":
    run()
