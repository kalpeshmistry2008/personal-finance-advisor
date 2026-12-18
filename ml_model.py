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


def _assign_risk_label(savings_rate):
    if savings_rate >= 25:
        return "Low Risk"
    elif savings_rate >= 15:
        return "Moderate Risk"
    return "High Risk"


def train_and_evaluate_model(csv_path="data.csv"):
    """
    Loads the real Kaggle Indian Personal Finance dataset, engineers spending-ratio
    features, performs an 80/20 train-test split, and trains a Random Forest Classifier.
    """
    df = pd.read_csv(csv_path)

    # Target creation from actual Disposable Income / Income ratio
    savings_rate = (df["Disposable_Income"] / df["Income"]) * 100.0
    y = savings_rate.apply(_assign_risk_label)

    # Feature engineering (spending ratios as % of Income)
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

    # 80% Training, 20% Testing split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=60,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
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
        "total_rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "sample_df": df[["Income", "Age", "Occupation", "City_Tier", "Rent", "Groceries", "Eating_Out", "Disposable_Income"]].head(10),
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