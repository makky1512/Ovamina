
import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = os.environ.get("PCOS_DATA_PATH", "PCOS_data_without_infertility.xlsx")
MODEL_PATH = os.environ.get("OVAMINA_MODEL", "model.pkl")

DISPLAY_FEATURES = [
    "Age (yrs)",
    "Weight (Kg)",
    "Height(Cm)",
    "Cycle length(days)",
    "FSH(mIU/mL)",
    "LH(mIU/mL)",
    "AMH(ng/mL)",
    "Follicle No. (L)",
    "Follicle No. (R)",
    "Avg. F size (L) (mm)",
    "Avg. F size (R) (mm)",
    "Endometrium (mm)",
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)",
]

# --- Map display labels -> actual dataset columns---
COLMAP = {
    "Age (yrs)": " Age (yrs)",              
    "Weight (Kg)": "Weight (Kg)",
    "Height(Cm)": "Height(Cm) ",           
    "Cycle length(days)": "Cycle length(days)",
    "FSH(mIU/mL)": "FSH(mIU/mL)",
    "LH(mIU/mL)": "LH(mIU/mL)",
    "AMH(ng/mL)": "AMH(ng/mL)",
    "Follicle No. (L)": "Follicle No. (L)",
    "Follicle No. (R)": "Follicle No. (R)",
    "Avg. F size (L) (mm)": "Avg. F size (L) (mm)",
    "Avg. F size (R) (mm)": "Avg. F size (R) (mm)",
    "Endometrium (mm)": "Endometrium (mm)",
    "Weight gain(Y/N)": "Weight gain(Y/N)",
    "hair growth(Y/N)": "hair growth(Y/N)",
    "Skin darkening (Y/N)": "Skin darkening (Y/N)",
    "Hair loss(Y/N)": "Hair loss(Y/N)",
    "Pimples(Y/N)": "Pimples(Y/N)",
    "Fast food (Y/N)": "Fast food (Y/N)",
    "Reg.Exercise(Y/N)": "Reg.Exercise(Y/N)",
}

TARGET_COL = "PCOS (Y/N)"

YN_FEATURES = {
    "Weight gain(Y/N)",
    "hair growth(Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)",
}

def _coerce_yes_no(series: pd.Series) -> pd.Series:
    """Convert Y/N or strings to 0/1; leave 0/1 as is; handle NaNs."""
    s = series.astype(str).str.strip().str.upper()
    s = s.replace({"Y": 1, "N": 0, "YES": 1, "NO": 0})
    
    s = pd.to_numeric(s, errors="coerce")
    return s.fillna(0).astype(int)

def train_and_save_model():
    
    df = pd.read_excel(DATA_PATH)


    missing = [COLMAP[d] for d in DISPLAY_FEATURES if COLMAP[d] not in df.columns]
    if missing:
        raise ValueError(f"Missing expected dataset columns: {missing}")

    X_raw = df[[COLMAP[d] for d in DISPLAY_FEATURES]].copy()
    X_raw.columns = DISPLAY_FEATURES  

    
    for lab in DISPLAY_FEATURES:
        if lab in YN_FEATURES:
            X_raw[lab] = _coerce_yes_no(X_raw[lab])

    
    for lab in DISPLAY_FEATURES:
        if lab not in YN_FEATURES:
            X_raw[lab] = pd.to_numeric(X_raw[lab], errors="coerce")

    # Simple imputation (median)
    X = X_raw.copy()
    X = X.fillna(X.median(numeric_only=True))

    # Target
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")
    y = df[TARGET_COL]
    y = _coerce_yes_no(y)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced_subsample",
        max_depth=None,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    
    try:
        acc = model.score(X_test, y_test)
        print(f"Saved {MODEL_PATH}. Test accuracy: {acc:.3f}. Features: {list(model.feature_names_in_)}")
    except Exception as e:
        print("Model saved, but could not compute test accuracy:", e)

if __name__ == "__main__":
    train_and_save_model()
