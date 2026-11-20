"""Loading, cleaning and feature engineering for the Telco and Hillstrom data."""
import numpy as np
import pandas as pd

from . import config as C

ADDON_COLS = ["Online Security", "Online Backup", "Device Protection",
              "Tech Support", "Streaming TV", "Streaming Movies"]


def load_telco(path=C.TELCO_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    # Total Charges is stored as text; blanks are brand-new customers (tenure 0).
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df.loc[df["Total Charges"].isna(), "Total Charges"] = 0.0
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["n_addon_services"] = (out[ADDON_COLS] == "Yes").sum(axis=1)
    out["charge_per_tenure"] = out["Total Charges"] / out["Tenure Months"].clip(lower=1)
    out["is_new_customer"] = (out["Tenure Months"] <= 6).astype(int)
    return out


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Feature frame for the classifier: no IDs, no leakage, no geography."""
    df = add_features(df)
    cols = C.NUMERIC_FEATURES + C.ENGINEERED_FEATURES + C.CATEGORICAL_FEATURES
    X = df[cols].copy()
    for col in C.CATEGORICAL_FEATURES:
        X[col] = X[col].astype("category")
    return X


def load_hillstrom(target: str = "visit") -> pd.DataFrame:
    """Hillstrom MineThatData email experiment (randomised, 64k customers).

    Treatment = any email (mens or womens) vs no email; outcome = site visit.
    """
    from sklift.datasets import fetch_hillstrom

    bunch = fetch_hillstrom(target_col=target, data_home=str(C.DATA_RAW))
    df = bunch.data.copy()
    df["treatment"] = (bunch.treatment != "No E-Mail").astype(int)
    df["campaign"] = bunch.treatment.values
    df["target"] = bunch.target.astype(int).values
    df = pd.get_dummies(df, columns=["history_segment", "zip_code", "channel"],
                        drop_first=True, dtype=int)
    return df


def hillstrom_features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("treatment", "campaign", "target")]


def train_test_ids(df: pd.DataFrame, test_size=C.TEST_SIZE, seed=C.RANDOM_STATE):
    """Stratified split returned as boolean mask, shared by all Telco models."""
    from sklearn.model_selection import train_test_split

    idx_train, _ = train_test_split(df.index, test_size=test_size,
                                    stratify=df[C.EVENT_COL], random_state=seed)
    return np.isin(df.index, idx_train)
