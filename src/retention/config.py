"""Central configuration: paths, column groups and business assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
TELCO_PATH = DATA_RAW / "Telco_customer_churn.xlsx"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2

ID_COL = "CustomerID"
DURATION_COL = "Tenure Months"
EVENT_COL = "Churn Value"

# Columns that must never be used as features.
# - Churn Label / Churn Reason are the target in another form.
# - Churn Score is IBM's own churn model output (target leakage).
# - Geography columns are near-unique and mostly noise for 7k rows.
LEAKAGE_COLS = ["Churn Label", "Churn Score", "Churn Reason"]
DROP_COLS = ["Count", "Country", "State", "City", "Zip Code", "Lat Long",
             "Latitude", "Longitude", "CLTV", *LEAKAGE_COLS]

NUMERIC_FEATURES = ["Monthly Charges", "Total Charges", "Tenure Months"]
CATEGORICAL_FEATURES = [
    "Gender", "Senior Citizen", "Partner", "Dependents", "Phone Service",
    "Multiple Lines", "Internet Service", "Online Security", "Online Backup",
    "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies",
    "Contract", "Paperless Billing", "Payment Method",
]
ENGINEERED_FEATURES = ["n_addon_services", "charge_per_tenure", "is_new_customer"]

# Retention-offer economics (assumptions, overridable in the app).
OFFER_COST = 50.0          # cost of one retention offer (e.g. one month discount)
SAVE_RATE = 0.30           # share of would-be churners an offer retains
MARGIN = 0.60              # gross margin applied to customer lifetime value
