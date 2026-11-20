"""Time-to-churn modelling: Kaplan-Meier, penalised Cox PH and Weibull AFT.

The Cox model, concordance and KM-based calibration code started from the
original telco-churn-survival-analysis project; this module adds model
comparison, a proportional-hazards check, KM segment plots and conditional
remaining-lifetime estimates used by the retention policy.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config as C
from .data import load_telco

RANDOM_STATE = C.RANDOM_STATE
PENALIZER = 0.1
HOLDOUT_SIZE = C.TEST_SIZE
CV_FOLDS = 5
CALIBRATION_HORIZONS = (6, 12)
CALIBRATION_BINS = 5

NUMERIC_FEATURES = ['Monthly Charges']
CATEGORICAL_FEATURES = [c for c in C.CATEGORICAL_FEATURES if c != 'Gender']
DURATION_COL = C.DURATION_COL
EVENT_COL = C.EVENT_COL
MODEL_FEATURES = [DURATION_COL, EVENT_COL, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Select modeling columns, clean missing data, and one-hot encode categoricals."""
    subset = df[MODEL_FEATURES].copy()
    subset.dropna(inplace=True)
    # Survival models need strictly positive durations (tenure 0 = joined this month).
    subset[DURATION_COL] = subset[DURATION_COL].clip(lower=0.5)
    return pd.get_dummies(subset, columns=CATEGORICAL_FEATURES, drop_first=True, dtype=float)


def build_model() -> CoxPHFitter:
    return CoxPHFitter(penalizer=PENALIZER)


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[DURATION_COL, EVENT_COL])


def extract_survival_at_horizon(survival_matrix: pd.DataFrame, horizon: float) -> np.ndarray:
    times = survival_matrix.index.to_numpy(dtype=float)
    if horizon <= 0:
        return np.ones(survival_matrix.shape[1], dtype=float)
    if horizon > times.max():
        return np.full(survival_matrix.shape[1], np.nan, dtype=float)

    idx = np.searchsorted(times, horizon, side='right') - 1
    if idx < 0:
        return np.ones(survival_matrix.shape[1], dtype=float)
    return survival_matrix.iloc[idx].to_numpy(dtype=float)


def c_index_for_split(model: CoxPHFitter, df: pd.DataFrame) -> float:
    partial_hazard = model.predict_partial_hazard(feature_frame(df))
    return float(
        concordance_index(
            df[DURATION_COL],
            -partial_hazard.to_numpy().ravel(),
            df[EVENT_COL],
        )
    )


def cross_validated_concordance(encoded_df: pd.DataFrame) -> dict:
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_scores: list[float] = []

    for train_idx, val_idx in splitter.split(encoded_df, encoded_df[EVENT_COL]):
        train_df = encoded_df.iloc[train_idx]
        val_df = encoded_df.iloc[val_idx]

        model = build_model()
        model.fit(train_df, duration_col=DURATION_COL, event_col=EVENT_COL)
        fold_scores.append(c_index_for_split(model, val_df))

    return {
        'fold_scores': [float(score) for score in fold_scores],
        'mean': float(np.mean(fold_scores)),
        'std': float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
    }


def calibration_table(
    durations: pd.Series,
    events: pd.Series,
    predicted_event_prob: np.ndarray,
    horizon: int,
    n_bins: int = CALIBRATION_BINS,
) -> tuple[list[dict], float]:
    calibration_df = pd.DataFrame(
        {
            'duration': durations.to_numpy(dtype=float),
            'event': events.to_numpy(dtype=int),
            'predicted_event_prob': predicted_event_prob,
        }
    ).dropna()

    if calibration_df.empty:
        return [], float('nan')

    unique_scores = calibration_df['predicted_event_prob'].nunique()
    if unique_scores < 2:
        kmf = KaplanMeierFitter()
        kmf.fit(calibration_df['duration'], event_observed=calibration_df['event'])
        observed_event_prob = 1.0 - float(kmf.predict(horizon))
        mean_pred = float(calibration_df['predicted_event_prob'].mean())
        abs_error = abs(mean_pred - observed_event_prob)
        table = [
            {
                'bin': 'all',
                'n': int(len(calibration_df)),
                'mean_predicted_event_prob': mean_pred,
                'observed_event_prob_km': observed_event_prob,
                'absolute_error': abs_error,
            }
        ]
        return table, abs_error

    bins = min(n_bins, int(unique_scores))
    calibration_df['bin'] = pd.qcut(
        calibration_df['predicted_event_prob'],
        q=bins,
        labels=False,
        duplicates='drop',
    )

    table: list[dict] = []
    weighted_error = 0.0
    total_n = len(calibration_df)

    for bin_id, group in calibration_df.groupby('bin', sort=True):
        kmf = KaplanMeierFitter()
        kmf.fit(group['duration'], event_observed=group['event'])
        observed_event_prob = 1.0 - float(kmf.predict(horizon))
        mean_pred = float(group['predicted_event_prob'].mean())
        abs_error = abs(mean_pred - observed_event_prob)
        weighted_error += abs_error * (len(group) / total_n)
        table.append(
            {
                'bin': int(bin_id) + 1,
                'n': int(len(group)),
                'mean_predicted_event_prob': mean_pred,
                'observed_event_prob_km': observed_event_prob,
                'absolute_error': abs_error,
            }
        )

    return table, float(weighted_error)


def evaluate_train_holdout(encoded_df: pd.DataFrame) -> dict:
    train_df, holdout_df = train_test_split(
        encoded_df,
        test_size=HOLDOUT_SIZE,
        random_state=RANDOM_STATE,
        stratify=encoded_df[EVENT_COL],
    )

    model = build_model()
    model.fit(train_df, duration_col=DURATION_COL, event_col=EVENT_COL)

    holdout_survival = model.predict_survival_function(feature_frame(holdout_df))
    holdout_calibration: dict[str, dict] = {}

    for horizon in CALIBRATION_HORIZONS:
        survival_probs = extract_survival_at_horizon(holdout_survival, horizon)
        predicted_event_prob = 1.0 - survival_probs
        table, ice = calibration_table(
            durations=holdout_df[DURATION_COL],
            events=holdout_df[EVENT_COL],
            predicted_event_prob=predicted_event_prob,
            horizon=horizon,
        )
        holdout_calibration[str(horizon)] = {
            'weighted_absolute_calibration_error': ice,
            'bin_summary': table,
        }

    return {
        'train_rows': int(len(train_df)),
        'holdout_rows': int(len(holdout_df)),
        'train_event_rate': float(train_df[EVENT_COL].mean()),
        'holdout_event_rate': float(holdout_df[EVENT_COL].mean()),
        'train_c_index': c_index_for_split(model, train_df),
        'holdout_c_index': c_index_for_split(model, holdout_df),
        'holdout_calibration': holdout_calibration,
    }


def train_final_model(encoded_df: pd.DataFrame) -> CoxPHFitter:
    """Fit the production model on the full encoded dataset."""
    model = build_model()
    model.fit(encoded_df, duration_col=DURATION_COL, event_col=EVENT_COL)
    return model


def compare_models(encoded_df: pd.DataFrame) -> dict:
    """Holdout C-index for Cox PH vs Weibull AFT (same features, same split)."""
    train_df, test_df = train_test_split(encoded_df, test_size=HOLDOUT_SIZE,
                                         random_state=RANDOM_STATE,
                                         stratify=encoded_df[EVENT_COL])
    cox = build_model().fit(train_df, duration_col=DURATION_COL, event_col=EVENT_COL)
    aft = WeibullAFTFitter(penalizer=PENALIZER).fit(train_df, duration_col=DURATION_COL,
                                                     event_col=EVENT_COL)
    aft_pred = aft.predict_median(feature_frame(test_df)).to_numpy().ravel()
    return {
        'cox_ph': c_index_for_split(cox, test_df),
        # AFT predicts time, so higher prediction = lower risk (no sign flip).
        'weibull_aft': float(concordance_index(test_df[DURATION_COL], aft_pred,
                                               test_df[EVENT_COL])),
    }


def ph_assumption_check(model: CoxPHFitter, encoded_df: pd.DataFrame, top: int = 8) -> list[dict]:
    """Schoenfeld-residual test; small p-values flag time-varying effects."""
    res = proportional_hazard_test(model, encoded_df, time_transform='rank')
    table = res.summary.sort_values('p').head(top)
    return [{'covariate': str(i), 'p_value': float(r['p'])} for i, r in table.iterrows()]


def plot_km_by(df: pd.DataFrame, column: str, path) -> float:
    """Kaplan-Meier retention curves per segment; returns log-rank p-value."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for level, grp in df.groupby(column):
        KaplanMeierFitter().fit(grp[DURATION_COL], grp[EVENT_COL], label=str(level)).plot_survival_function(ax=ax, ci_show=False)
    ax.set(xlabel='Tenure (months)', ylabel='Share still subscribed', title=f'Retention by {column}')
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    test = multivariate_logrank_test(df[DURATION_COL], df[column], df[EVENT_COL])
    return float(test.p_value)


def plot_hazard_ratios(model: CoxPHFitter, path, top: int = 12) -> None:
    hr = model.summary['exp(coef)'].sort_values()
    hr = pd.concat([hr.head(top // 2), hr.tail(top // 2)])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(hr.index, hr.values, color=['#2a9d8f' if v < 1 else '#e76f51' for v in hr.values])
    ax.axvline(1, color='black', lw=0.8)
    ax.set(xscale='log', xlabel='Hazard ratio (log scale)', title='Cox PH: what speeds up / slows down churn')
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def expected_remaining_months(model: CoxPHFitter, X: pd.DataFrame, tenure: np.ndarray,
                              horizon: int = 24) -> np.ndarray:
    """Expected months retained over the next `horizon` months, conditional on
    having survived to current tenure: sum_k S(t+k)/S(t)."""
    surv = model.predict_survival_function(X)
    times = surv.index.to_numpy(dtype=float)
    out = np.empty(len(X))
    for j in range(len(X)):
        col = surv.iloc[:, j].to_numpy()
        s_at = lambda t: np.interp(t, times, col, left=1.0, right=col[-1])
        s_now = max(s_at(tenure[j]), 1e-6)
        out[j] = sum(s_at(tenure[j] + k) / s_now for k in range(1, horizon + 1))
    return out


def run(save: bool = True) -> dict:
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_telco()
    encoded_df = prepare_dataset(raw)

    cv_metrics = cross_validated_concordance(encoded_df)
    split_metrics = evaluate_train_holdout(encoded_df)
    comparison = compare_models(encoded_df)
    final_model = train_final_model(encoded_df)

    km_p = {col: plot_km_by(raw, col, C.FIGURES_DIR / f'km_{col.lower().replace(" ", "_")}.png')
            for col in ['Contract', 'Internet Service', 'Payment Method']}
    plot_hazard_ratios(final_model, C.FIGURES_DIR / 'cox_hazard_ratios.png')

    evaluation = {
        'cross_validated_c_index': cv_metrics,
        'train_holdout': split_metrics,
        'model_comparison_holdout_c_index': comparison,
        'km_logrank_p_values': km_p,
        'ph_assumption_lowest_p': ph_assumption_check(final_model, encoded_df),
    }
    if save:
        joblib.dump({'model': final_model, 'columns': feature_frame(encoded_df).columns.tolist(),
                     'numeric_features': NUMERIC_FEATURES, 'categorical_features': CATEGORICAL_FEATURES,
                     'duration_col': DURATION_COL, 'event_col': EVENT_COL, 'evaluation': evaluation},
                    C.MODELS_DIR / 'survival_model.pkl')
        (C.REPORTS_DIR / 'survival_metrics.json').write_text(json.dumps(evaluation, indent=2))
    print(f"[survival] CV C-index {cv_metrics['mean']:.3f} | holdout Cox {comparison['cox_ph']:.3f} "
          f"vs Weibull AFT {comparison['weibull_aft']:.3f}")
    return evaluation


if __name__ == '__main__':
    run()
