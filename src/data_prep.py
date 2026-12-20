"""
data_prep.py — Stage 2: data cleaning, feature engineering, leakage-safe
preprocessing and splitting for the Hospital Readmission pipeline.

Implement the functions below; they are imported by Data_Preparation.ipynb and by
src/train.py. Expected end state: a model frame of ~69,973 rows at ~9% positive, and a
stratified train/val/test split with the preprocessor fit on the TRAIN split only.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

import config as cfg

ID_CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]

DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
SPECIALTY_TOP_K = 10

# ICD-9 primary-diagnosis groups (Strack et al. 2014, the reference grouping for this
# dataset). Ranges are on the integer part of the code; V/E codes and NaN fall to 'Other'.
ICD9_RANGES = [
    ((390, 459), "Circulatory"), ((785, 785), "Circulatory"),
    ((460, 519), "Respiratory"), ((786, 786), "Respiratory"),
    ((520, 579), "Digestive"),   ((787, 787), "Digestive"),
    ((800, 999), "Injury"),
    ((710, 739), "Musculoskeletal"),
    ((580, 629), "Genitourinary"), ((788, 788), "Genitourinary"),
    ((140, 239), "Neoplasms"),
]


def load_raw():
    """TODO: read cfg.RAW_CSV with na_values=['?'] so '?' becomes NaN; return the DataFrame."""
    return pd.read_csv(cfg.RAW_CSV, na_values=["?"])


def clean(df):
    """TODO (Stage 2.1): keep the FIRST encounter per patient (drop_duplicates('patient_nbr'))
    to prevent patient-level leakage; drop expired/hospice discharges
    (discharge_disposition_id in cfg.EXPIRED_HOSPICE_DISPOSITIONS); build the binary target
    cfg.TARGET = 1 if readmitted == '<30' else 0; drop the cfg.DROP_COLS that are present.
    Return the cleaned frame (~69,973 rows, ~9% positive)."""
    out = df.copy()

    # 2.1.2 — one row per patient (first encounter) so train/test rows are independent
    out = out.drop_duplicates(subset="patient_nbr", keep="first")

    # 2.1.2 — expired / hospice discharges cannot be readmitted: invalid negatives
    out = out[~out["discharge_disposition_id"].isin(cfg.EXPIRED_HOSPICE_DISPOSITIONS)].copy()

    # 2.1.3 — binary target, then drop the multi-class source column (leakage)
    out[cfg.TARGET] = (out["readmitted"] == "<30").astype(int)
    out = out.drop(columns=["readmitted"])

    # 2.1.1 — identifiers, ~97% missing and constant/zero-variance columns
    out = out.drop(columns=[c for c in cfg.DROP_COLS if c in out.columns])

    return out.reset_index(drop=True)


def _group_icd9(code):
    """Map one ICD-9 code string to a clinical category."""
    if pd.isna(code):
        return "Other"
    code = str(code)
    if code.startswith(("V", "E")):          # supplementary / external-cause codes
        return "Other"
    try:
        value = float(code)
    except ValueError:
        return "Other"
    if 250 <= value < 251:                   # 250.xx — diabetes mellitus
        return "Diabetes"
    whole = int(value)
    for (low, high), label in ICD9_RANGES:
        if low <= whole <= high:
            return label
    return "Other"


def engineer_features(df):
    """TODO (Stage 2.2): group ICD9 diag_1/2/3 into clinical categories; map the age band to a
    numeric midpoint; service_utilization = number_outpatient + number_emergency + number_inpatient;
    num_med_changes = count of 'Up'/'Down' across cfg.MED_COLS; collapse high-cardinality
    medical_specialty to top-k + 'Other'. Return the engineered frame."""
    out = df.copy()

    # 2.2.1 — collapse high-cardinality ICD-9 codes (~700 distinct) into clinical categories
    for col in DIAG_COLS:
        out[col] = out[col].map(_group_icd9)

    # 2.2.2 — age band '[70-80)' -> 75: an ordered numeric the models can use directly
    out["age"] = out["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(float).mean(axis=1)

    # 2.2.2 — total prior-year contact with the hospital: the strongest readmission signal
    out["service_utilization"] = (out["number_outpatient"] + out["number_emergency"]
                                 + out["number_inpatient"])

    # 2.2.2 — how actively the regimen was adjusted this stay (instability proxy)
    med_cols = [c for c in cfg.MED_COLS if c in out.columns]
    out["num_med_changes"] = out[med_cols].isin(["Up", "Down"]).sum(axis=1)

    # 2.2.2 — ~70 specialties, ~49% missing: keep the top-k, bucket the long tail.
    # Frequency-based only (no target involved), so this introduces no target leakage.
    specialty = out["medical_specialty"]
    top = specialty.value_counts().nlargest(SPECIALTY_TOP_K).index
    out["medical_specialty"] = specialty.where(specialty.isin(top), "Other")

    return out


def get_feature_lists(df):
    """TODO: return (numeric_cols, categorical_cols), excluding cfg.TARGET."""
    features = df.drop(columns=[cfg.TARGET], errors="ignore")
    # the *_id codes are integers but carry no ordinal meaning -> treat as categorical
    numeric = [c for c in features.select_dtypes(include="number").columns
               if c not in ID_CODE_COLS]
    categorical = [c for c in features.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(numeric, categorical):
    """TODO (Stage 2.3): return ONE ColumnTransformer — numeric: median SimpleImputer + StandardScaler;
    categorical: constant SimpleImputer + OneHotEncoder(handle_unknown='ignore'). Do NOT fit it here
    (it is fit on the TRAIN split only)."""
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def get_model_frame():
    """TODO: return engineer_features(clean(load_raw()))."""
    return engineer_features(clean(load_raw()))


def get_splits(df=None):
    """TODO (Stage 2.4): create a STRATIFIED train/val/test split using cfg.RANDOM_STATE,
    cfg.TEST_SIZE and cfg.VAL_SIZE (val taken from the train split). Return
    X_train, X_val, X_test, y_train, y_val, y_test. The class ratio must be preserved across splits;
    the preprocessor is fit on TRAIN only (in the notebook / train.py), never on the full data."""
    if df is None:
        df = get_model_frame()

    X = df.drop(columns=[cfg.TARGET])
    y = df[cfg.TARGET]

    # split FIRST, stratified, before anything is fit
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, stratify=y, random_state=cfg.RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=cfg.VAL_SIZE, stratify=y_train,
        random_state=cfg.RANDOM_STATE)

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    frame = get_model_frame()
    rate = frame[cfg.TARGET].mean()
    print(f"model frame: {frame.shape[0]:,} rows x {frame.shape[1]} cols, "
          f"positive rate {rate:.2%}")
    assert 69_000 < len(frame) < 71_000, len(frame)
    assert 0.08 < rate < 0.10, rate

    Xtr, Xva, Xte, ytr, yva, yte = get_splits(frame)
    print(f"train {len(Xtr):,} ({ytr.mean():.2%})  val {len(Xva):,} ({yva.mean():.2%})  "
          f"test {len(Xte):,} ({yte.mean():.2%})")
    assert len(Xtr) + len(Xva) + len(Xte) == len(frame)
    for name, part in [("train", ytr), ("val", yva), ("test", yte)]:
        assert abs(part.mean() - rate) < 0.005, (name, part.mean())

    num, cat = get_feature_lists(frame)
    print(f"{len(num)} numeric + {len(cat)} categorical = {len(num) + len(cat)} features")
    pre = build_preprocessor(num, cat)
    assert not hasattr(pre, "transformers_"), "preprocessor must be returned unfitted"
    print("OK — splits stratified, preprocessor unfitted")
