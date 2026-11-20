"""Customer Retention Studio - Streamlit front end.

Tabs: single-customer risk (churn probability + SHAP + survival curve),
batch scoring, campaign planner (profit vs. contacts), uplift results.
Run `python run_pipeline.py` first to create models/ and reports/.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from retention import config as C  # noqa: E402
from retention import survival as S  # noqa: E402
from retention.data import ADDON_COLS, model_frame  # noqa: E402
from retention.policy import realised_profit  # noqa: E402

st.set_page_config(page_title="Customer Retention Studio", layout="wide")


@st.cache_resource
def load_models():
    missing = [p for p in ["churn_classifier.pkl", "survival_model.pkl"] if not (C.MODELS_DIR / p).exists()]
    if missing:
        st.error(f"Missing {missing}. Run `python run_pipeline.py` first.")
        st.stop()
    return joblib.load(C.MODELS_DIR / "churn_classifier.pkl"), joblib.load(C.MODELS_DIR / "survival_model.pkl")


def read_json(name):
    p = C.REPORTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


clf_bundle, surv_bundle = load_models()
cox = surv_bundle["model"]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    X = model_frame(df)
    for col, cats in clf_bundle["categories"].items():
        X[col] = pd.Categorical(X[col].astype(str), categories=cats)
    return X[clf_bundle["features"]]


def cox_features(df: pd.DataFrame) -> pd.DataFrame:
    enc = pd.get_dummies(df[S.NUMERIC_FEATURES + S.CATEGORICAL_FEATURES],
                         columns=S.CATEGORICAL_FEATURES, dtype=float)
    return enc.reindex(columns=surv_bundle["columns"], fill_value=0.0)


def conditional_curve(df_row: pd.DataFrame, tenure: int, horizon: int = 36) -> pd.Series:
    surv = cox.predict_survival_function(cox_features(df_row)).iloc[:, 0]
    t, v = surv.index.to_numpy(float), surv.to_numpy()
    s = lambda m: np.interp(m, t, v, left=1.0, right=v[-1])
    base = max(s(tenure), 1e-6)
    return pd.Series([s(tenure + k) / base for k in range(horizon + 1)], index=range(horizon + 1))


def sidebar_customer() -> pd.DataFrame:
    sb = st.sidebar
    sb.header("Customer profile")
    tenure = sb.slider("Tenure (months)", 0, 72, 8)
    monthly = sb.slider("Monthly charges ($)", 18.0, 120.0, 80.0)
    contract = sb.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = sb.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
    paperless = sb.selectbox("Paperless billing", ["Yes", "No"])
    internet = sb.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    with sb.expander("Add-on services"):
        addons = {c: ("No internet service" if internet == "No" else st.selectbox(c, ["No", "Yes"], key=c))
                  for c in ADDON_COLS}
    with sb.expander("Household & phone"):
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        phone = st.selectbox("Phone service", ["Yes", "No"])
        lines = "No phone service" if phone == "No" else st.selectbox("Multiple lines", ["No", "Yes"])
    return pd.DataFrame([{
        "Tenure Months": tenure, "Monthly Charges": monthly, "Total Charges": monthly * tenure,
        "Contract": contract, "Payment Method": payment, "Paperless Billing": paperless,
        "Internet Service": internet, **addons, "Gender": gender, "Senior Citizen": senior,
        "Partner": partner, "Dependents": dependents, "Phone Service": phone, "Multiple Lines": lines,
    }])


st.title("Customer Retention Studio")
st.caption("Who is likely to leave, when, and is it worth paying to keep them?")
tab_one, tab_batch, tab_plan, tab_uplift = st.tabs(
    ["Single customer", "Batch scoring", "Campaign planner", "Uplift (who to contact)"])

customer = sidebar_customer()

with tab_one:
    X = prepare(customer)
    p = float(clf_bundle["model"].predict_proba(X)[:, 1][0])
    tenure = int(customer["Tenure Months"].iloc[0])
    curve = conditional_curve(customer, tenure)
    exp_months = float(curve.iloc[1:25].sum())
    value = customer["Monthly Charges"].iloc[0] * exp_months * C.MARGIN
    gain = p * C.SAVE_RATE * value - C.OFFER_COST

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Churn probability", f"{p:.0%}")
    c2.metric("Still here in 12 months", f"{curve.iloc[12]:.0%}")
    c3.metric("Expected months (next 24)", f"{exp_months:.1f}")
    c4.metric("Expected gain of an offer", f"${gain:,.0f}",
              help=f"p × save rate {C.SAVE_RATE:.0%} × margin-adjusted value − ${C.OFFER_COST:.0f}")
    st.info("Recommend a retention offer." if gain > 0 else "An offer is not expected to pay back for this customer.")

    left, right = st.columns(2)
    with left:
        st.subheader("Why this score? (SHAP)")
        sv = shap.TreeExplainer(clf_bundle["explain_model"])(X)
        fig = plt.figure()
        shap.plots.waterfall(sv[0], max_display=10, show=False)
        st.pyplot(fig, clear_figure=True)
    with right:
        st.subheader("Retention curve from today (Cox PH)")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(curve.index, curve.values, color="#264653")
        ax.set(xlabel="Months from now", ylabel="P(still subscribed)", ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        st.pyplot(fig, clear_figure=True)

with tab_batch:
    st.write("Upload a CSV/XLSX with the IBM Telco columns. Each row is scored and ranked by expected gain.")
    up = st.file_uploader("Customer file", type=["csv", "xlsx"])
    if up is not None:
        df = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce").fillna(0)
        df["p_churn"] = clf_bundle["model"].predict_proba(prepare(df))[:, 1]
        df["exp_months_24"] = S.expected_remaining_months(
            cox, cox_features(df), df["Tenure Months"].to_numpy(float).clip(min=0.5))
        df["expected_gain"] = df["p_churn"] * C.SAVE_RATE * df["Monthly Charges"] * df["exp_months_24"] * C.MARGIN - C.OFFER_COST
        df["recommend_offer"] = df["expected_gain"] > 0
        out = df.sort_values("expected_gain", ascending=False)
        st.metric("Customers recommended for an offer", f"{int(out.recommend_offer.sum())} / {len(out)}")
        st.dataframe(out[[c for c in [C.ID_COL, "p_churn", "exp_months_24", "expected_gain", "recommend_offer"] if c in out]].head(200))
        st.download_button("Download scored file", out.to_csv(index=False), "scored_customers.csv")

with tab_plan:
    st.write("Realised profit on the **holdout set**: only true churners can be saved, every contact costs money.")
    scores_path = C.REPORTS_DIR / "holdout_scores.csv"
    if scores_path.exists():
        h = pd.read_csv(scores_path)
        a, b, c = st.columns(3)
        save_rate = a.slider("Save rate (share of churners an offer keeps)", 0.05, 0.8, C.SAVE_RATE, 0.05)
        cost = b.slider("Offer cost ($)", 5, 200, int(C.OFFER_COST), 5)
        margin = c.slider("Gross margin", 0.2, 0.9, C.MARGIN, 0.05)
        eg = h["p_churn"] * save_rate * h["Monthly Charges"] * h["exp_months_24"] * margin - cost
        orders = {"Rank by expected gain": np.argsort(-eg.to_numpy()),
                  "Rank by churn probability": np.argsort(-h["p_churn"].to_numpy()),
                  "Random": np.random.default_rng(0).permutation(len(h))}
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, o in orders.items():
            cur = realised_profit(h, o, save_rate, cost, margin)
            ax.plot(np.arange(len(cur)) / len(h) * 100, cur / 1000, label=name)
        k = int((eg > 0).sum())
        ax.axvline(k / len(h) * 100, ls=":", color="grey")
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xlabel="% contacted", ylabel="Profit ($000)"); ax.legend(); ax.grid(alpha=0.3)
        st.pyplot(fig, clear_figure=True)
        best = realised_profit(h, orders["Rank by expected gain"], save_rate, cost, margin)
        st.metric("Policy: contact customers with positive expected gain",
                  f"{k} customers → ${best[k]:,.0f}",
                  delta=f"${best[k] - realised_profit(h, orders['Random'], save_rate, cost, margin)[-1]:,.0f} vs contacting everyone")

with tab_uplift:
    u = read_json("uplift_metrics.json")
    if u:
        st.write("Churn models tell you **who is at risk**; uplift models tell you **who an offer will "
                 "actually change**. Trained on the Hillstrom randomised email experiment (64k customers).")
        st.metric("Average effect of an email on site visits", f"{u['average_treatment_effect_visit']*100:.1f} pp")
        st.dataframe(pd.DataFrame(u["learners"]).T.style.format("{:.4f}"))
        for f in ["qini_curve.png", "uplift_deciles.png"]:
            if (C.FIGURES_DIR / f).exists():
                st.image(str(C.FIGURES_DIR / f))
