import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

CLASS_LABELS = ["Low Risk", "Moderate Risk", "High Risk"]

FEATURE_COLUMNS = [
    "Income",
    "Rent_Pct",
    "Loan_Other_Needs_Pct",
    "Groceries_Pct",
    "Utilities_Pct",
    "Transport_Pct",
    "Eating_Out_Pct",
    "Entertainment_Pct",
    "Misc_Pct",
]

CORE_COLUMNS = [
    "Income",
    "Rent",
    "Loan_Repayment",
    "Insurance",
    "Groceries",
    "Transport",
    "Eating_Out",
    "Entertainment",
    "Utilities",
    "Healthcare",
    "Education",
    "Miscellaneous",
    "Disposable_Income",
]


def _assign_risk_label(savings_rate):
    if savings_rate >= 25:
        return "Low Risk"
    elif savings_rate >= 15:
        return "Moderate Risk"
    return "High Risk"


def _count_iqr_outliers(series):
    """Detects outliers using the 1.5 * IQR rule and returns (count, lower, upper)."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = max(0.0, q1 - 1.5 * iqr)
    upper = q3 + 1.5 * iqr
    count = int(((series < lower) | (series > upper)).sum())
    return count, lower, upper


def clean_and_preprocess(df_raw):
    """
    Full Data Cleaning & Preprocessing Pipeline:
    1. Raw Data Quality Audit (missing values, duplicates, negative savings, IQR outliers)
    2. Duplicate Removal & Missing Value Imputation (median for numeric, mode for text)
    3. Feature Selection (drop 14 irrelevant/redundant columns)
    4. Integrity Enforcement (positive income, non-negative expenses)
    5. Scale-Invariant Feature Engineering (convert raw Rs. expenses into % of Income)
    6. IQR Outlier Capping / Winsorization on engineered features
    """
    # --- Step 1: Raw Audit ---
    raw_rows, raw_cols = df_raw.shape
    raw_missing = int(df_raw.isnull().sum().sum())
    raw_duplicates = int(df_raw.duplicated().sum())
    neg_disposable = int((df_raw["Disposable_Income"] < 0).sum())
    raw_income_max = float(df_raw["Income"].max())

    raw_income_outliers, _, _ = _count_iqr_outliers(df_raw["Income"])
    raw_rent_outliers, _, _ = _count_iqr_outliers(df_raw["Rent"])
    raw_loan_outliers, _, _ = _count_iqr_outliers(df_raw["Loan_Repayment"])

    # --- Step 2: Duplicate Removal & Missing Value Imputation ---
    df = df_raw.drop_duplicates().copy()
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # --- Step 3: Dimensionality Reduction / Feature Selection ---
    dropped_cols = raw_cols - len(CORE_COLUMNS)
    df = df[CORE_COLUMNS].copy()

    # --- Step 4: Financial Sanity Check ---
    df = df[df["Income"] > 0].copy()
    expense_cols = [c for c in CORE_COLUMNS if c not in ("Income", "Disposable_Income")]
    for col in expense_cols:
        df[col] = df[col].clip(lower=0)

    # Target creation from true Disposable Income / Income ratio
    savings_rate = (df["Disposable_Income"] / df["Income"]) * 100.0
    y = savings_rate.apply(_assign_risk_label)

    # --- Step 5: Feature Engineering (Scale-Invariant Spending Ratios) ---
    X = pd.DataFrame({
        "Income": df["Income"],
        "Rent_Pct": (df["Rent"] / df["Income"]) * 100.0,
        "Loan_Other_Needs_Pct": (
            (df["Loan_Repayment"] + df["Insurance"] + df["Healthcare"] + df["Education"])
            / df["Income"]
        ) * 100.0,
        "Groceries_Pct": (df["Groceries"] / df["Income"]) * 100.0,
        "Utilities_Pct": (df["Utilities"] / df["Income"]) * 100.0,
        "Transport_Pct": (df["Transport"] / df["Income"]) * 100.0,
        "Eating_Out_Pct": (df["Eating_Out"] / df["Income"]) * 100.0,
        "Entertainment_Pct": (df["Entertainment"] / df["Income"]) * 100.0,
        "Misc_Pct": (df["Miscellaneous"] / df["Income"]) * 100.0,
    })

    # --- Step 6: IQR Outlier Capping (Winsorization) ---
    capped_total = 0
    income_upper_cap = raw_income_max
    for col in FEATURE_COLUMNS:
        cnt, lower, upper = _count_iqr_outliers(X[col])
        if cnt > 0:
            X[col] = X[col].clip(lower=lower, upper=upper)
            capped_total += cnt
            if col == "Income":
                income_upper_cap = float(upper)

    cleaning_summary = {
        "raw_rows": raw_rows,
        "clean_rows": len(X),
        "raw_cols": raw_cols,
        "dropped_cols": dropped_cols,
        "engineered_features": len(FEATURE_COLUMNS),
        "raw_missing": raw_missing,
        "clean_missing": int(X.isnull().sum().sum()),
        "raw_duplicates": raw_duplicates,
        "neg_disposable": neg_disposable,
        "raw_income_outliers": raw_income_outliers,
        "raw_rent_outliers": raw_rent_outliers,
        "raw_loan_outliers": raw_loan_outliers,
        "outliers_capped": capped_total,
        "raw_income_max": round(raw_income_max, 0),
        "capped_income_max": round(income_upper_cap, 0),
    }

    return X, y, cleaning_summary


def train_and_evaluate_model(csv_path="data.csv"):
    """
    Loads the Kaggle Indian Personal Finance dataset, runs the data cleaning and
    preprocessing pipeline, performs an 80/20 stratified split, and trains a
    Random Forest Classifier.
    """
    df_raw = pd.read_csv(csv_path)
    X, y, cleaning_summary = clean_and_preprocess(df_raw)

    # 80% Training, 20% Testing split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=60,
        max_depth=12,
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred) * 100.0
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)
    feature_importance = dict(zip(FEATURE_COLUMNS, model.feature_importances_))

    return {
        "model": model,
        "accuracy": round(accuracy, 2),
        "confusion_matrix": cm,
        "feature_importance": feature_importance,
        "total_rows": len(X),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "cleaning": cleaning_summary,
        "sample_df": df_raw[
            ["Income", "Age", "Occupation", "City_Tier", "Rent", "Groceries", "Eating_Out", "Disposable_Income"]
        ].head(10),
        "class_counts": y.value_counts().to_dict(),
    }


def predict_user_risk(model, income, needs_dict, wants_dict):
    """Predicts Financial Risk Level and confidence % for live user inputs."""
    safe_income = max(float(income), 1.0)
    features = pd.DataFrame([{
        "Income": safe_income,
        "Rent_Pct": (needs_dict["Rent / Housing"] / safe_income) * 100.0,
        "Loan_Other_Needs_Pct": (needs_dict["EMI / Health / Education"] / safe_income) * 100.0,
        "Groceries_Pct": (needs_dict["Groceries & Food"] / safe_income) * 100.0,
        "Utilities_Pct": (needs_dict["Bills & Utilities"] / safe_income) * 100.0,
        "Transport_Pct": (needs_dict["Transport / Commute"] / safe_income) * 100.0,
        "Eating_Out_Pct": (wants_dict["Dining Out"] / safe_income) * 100.0,
        "Entertainment_Pct": (wants_dict["Entertainment"] / safe_income) * 100.0,
        "Misc_Pct": (wants_dict["Shopping & Misc"] / safe_income) * 100.0,
    }])

    pred_label = model.predict(features)[0]
    probs = model.predict_proba(features)[0]
    confidence = float(np.max(probs)) * 100.0
    return pred_label, round(confidence, 1)