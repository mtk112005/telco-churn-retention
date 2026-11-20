# Customer Retention Studio: churn, time-to-churn and uplift

Most churn projects stop at "this customer has a 70% chance of leaving". A retention team needs answers to three further questions:

1. **Who** is likely to leave? *(classification)*
2. **When** will they leave, and how much revenue goes with them? *(survival analysis)*
3. **Will an offer actually change their mind**, and is the campaign worth paying for? *(uplift modelling + campaign economics)*

This project answers all three and wraps them in a Streamlit app.

![Profit curve](reports/figures/profit_curve.png)

## Results (holdout set, reproducible with `python run_pipeline.py`)

| Question | Model | Result |
|---|---|---|
| Who churns? | Logistic regression (baseline) | ROC-AUC 0.853, PR-AUC 0.663 |
| | XGBoost + isotonic calibration | **ROC-AUC 0.857, PR-AUC 0.670, Brier 0.132, top-decile lift 2.9×** |
| When? | Penalised Cox PH | C-index 0.861 ± 0.006 (5-fold CV), 0.850 holdout |
| | Weibull AFT | C-index 0.852 holdout |
| Who is persuadable? | Response model (common mistake) | Qini AUC 0.022 |
| | **X-learner** | **Qini AUC 0.038 (+77%)**; top decile uplift 12.6 pp vs 6.1 pp average |
| Is it worth it? | Contact everyone | $18.8k realised profit |
| | **Contact only customers with positive expected gain (45%)** | **$46.7k realised profit (2.5×)** |

### What I learned / design decisions

- **Leakage check first.** The IBM file includes `Churn Score` (IBM's own churn model output) and `Churn Reason`. Adding `Churn Score` alone pushes cross-validated AUC to 0.98, which is meaningless. Both are excluded and a unit test enforces it.
- **XGBoost barely beats logistic regression** (0.857 vs 0.853). On 7k rows of mostly categorical data that's expected. I kept XGBoost because its calibrated probabilities are slightly better and SHAP gives per-customer explanations, but the baseline is reported honestly.
- **Calibration matters more than AUC here**: the policy multiplies probability by money, so a well-ranked but miscalibrated model gives wrong campaign sizes.
- **Contract type is the dominant driver** (largest mean |SHAP|, log-rank p ≈ 0). The proportional-hazards test flags `Contract_Two year` (p < 1e-5), so its effect changes with tenure. A stratified Cox model or AFT is the next step.
- **Risk ≠ persuadability.** The Telco data has no treatment/control split, so it can't tell us who responds to an offer. I used the **Hillstrom randomised email experiment** (64k customers) to show the method. Ranking by *uplift* finds the persuadable customers far better than ranking by *likelihood to respond*.
- **The campaign isn't always profitable.** In the sensitivity table (`reports/policy_metrics.json`), contacting everyone loses money in 7 of 15 scenarios (e.g. any $100 offer with a save rate ≤ 40%). The targeted policy is profitable in 14 of 15 and only breaks even in the worst case (10% save rate, $100 offer).

## How the policy works

For each customer:

```
value_if_saved = monthly_charge × expected months retained over next 24 (Cox, conditional on tenure) × margin
expected_gain  = P(churn) × save_rate × value_if_saved − offer_cost
```

Contact the customer if `expected_gain > 0`. The policy is evaluated on **realised** holdout outcomes: only actual churners can be saved, and every contact costs money. Save rate, offer cost and margin are assumptions (`src/retention/config.py`), and the app has sliders for them.

## Project structure

```
├── app.py                    # Streamlit app: single customer, batch, campaign planner, uplift
├── run_pipeline.py           # runs every stage end to end
├── src/retention/
│   ├── config.py             # paths, feature groups, leakage list, business assumptions
│   ├── data.py               # loading, cleaning, feature engineering (Telco + Hillstrom)
│   ├── classifier.py         # logistic vs XGBoost, CV, calibration, SHAP
│   ├── survival.py           # KM, Cox PH, Weibull AFT, PH test, expected remaining lifetime
│   ├── uplift.py             # response / S / T / X-learner / class transformation, Qini
│   └── policy.py             # campaign economics, profit curves, sensitivity analysis
├── tests/                    # leakage, feature, uplift-recovery and profit-math tests
├── reports/                  # metrics JSON + figures (generated)
└── data/raw/                 # IBM Telco data (Hillstrom downloads automatically)
```

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py          # ~30 s, writes models/ and reports/
pytest -q
streamlit run app.py
```

## Figures

| | |
|---|---|
| ![KM](reports/figures/km_contract.png) | ![HR](reports/figures/cox_hazard_ratios.png) |
| ![SHAP](reports/figures/shap_beeswarm.png) | ![Calibration](reports/figures/calibration.png) |
| ![Qini](reports/figures/qini_curve.png) | ![Deciles](reports/figures/uplift_deciles.png) |

## Data

- **IBM Telco Customer Churn** (7,043 customers, 33 columns), IBM sample data.
- **Hillstrom MineThatData E-Mail Challenge** (64,000 customers, randomised: 2/3 emailed, 1/3 control), fetched via `scikit-uplift`.

## Limitations & next steps

- The save rate is assumed, not measured. In production it would come from a randomised retention pilot, and an uplift model trained on *that* experiment would replace the constant.
- Cox PH assumption is violated for contract type → try a stratified Cox model or time-varying coefficients.
- A single snapshot can't be split by time; real deployment needs an out-of-time validation.

## Acknowledgements

The Cox model, concordance and KM-calibration code started from Erinç Kılıç's
[telco-churn-survival-analysis](https://github.com/ErincKilic/telco-churn-survival-analysis) (MIT).
The classification, uplift, policy, sensitivity analysis, tests and the rebuilt app are new in this project.
