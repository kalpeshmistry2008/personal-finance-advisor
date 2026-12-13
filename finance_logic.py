import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def analyze_finances(income, needs_dict, wants_dict):
    """
    Computes totals, percentages, and a Financial Health Score (0-100)
    using NumPy arrays and the 50/30/20 budgeting rule.
    """
    needs_arr = np.array(list(needs_dict.values()), dtype=np.float64)
    wants_arr = np.array(list(wants_dict.values()), dtype=np.float64)

    total_needs = float(np.sum(needs_arr))
    total_wants = float(np.sum(wants_arr))
    total_expenses = total_needs + total_wants
    savings = income - total_expenses

    if income > 0:
        breakdown = np.array([total_needs, total_wants, max(savings, 0.0)])
        pcts = (breakdown / income) * 100.0
        needs_pct, wants_pct, savings_pct = float(pcts[0]), float(pcts[1]), float(pcts[2])
    else:
        needs_pct, wants_pct, savings_pct = 0.0, 0.0, 0.0

    score = 100.0
    if savings < 0:
        score -= 40.0
    if needs_pct > 50:
        score -= (needs_pct - 50) * 1.2
    if wants_pct > 30:
        score -= (wants_pct - 30) * 1.5
    if savings_pct < 20:
        score -= (20 - savings_pct) * 1.5

    health_score = int(np.clip(round(score), 0, 100))

    return {
        "income": income,
        "total_needs": total_needs,
        "total_wants": total_wants,
        "total_expenses": total_expenses,
        "savings": savings,
        "needs_pct": round(needs_pct, 2),
        "wants_pct": round(wants_pct, 2),
        "savings_pct": round(savings_pct, 2),
        "health_score": health_score,
        "emergency_fund_target": round(total_needs * 6, 2),
    }


def train_risk_classifier():
    """
    Trains a Logistic Regression ML model on 300 synthetic financial profiles
    using 3 features: [needs_pct, wants_pct, savings_pct].
    Classes: 'Low Risk', 'Moderate Risk', 'High Risk'.
    """
    rng = np.random.default_rng(42)
    X, y = [], []

    # 100 Low Risk profiles (Healthy savings >= 20%, controlled spending)
    for _ in range(100):
        needs = rng.uniform(25, 50)
        wants = rng.uniform(10, 30)
        savings = max(0.0, 100.0 - needs - wants)
        if savings >= 20:
            X.append([needs, wants, savings])
            y.append("Low Risk")

    # 100 Moderate Risk profiles (Borderline savings 8%-20%)
    for _ in range(100):
        needs = rng.uniform(45, 65)
        wants = rng.uniform(25, 40)
        savings = max(0.0, 100.0 - needs - wants)
        X.append([needs, wants, savings])
        y.append("Moderate Risk")

    # 100 High Risk profiles (Very low savings < 10% or overspending)
    for _ in range(100):
        needs = rng.uniform(55, 85)
        wants = rng.uniform(25, 55)
        savings = max(0.0, 100.0 - needs - wants)
        X.append([needs, wants, savings])
        y.append("High Risk")

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(np.array(X), np.array(y))
    return model


def predict_financial_risk(model, summary):
    """
    Uses the trained ML model to predict financial risk level and confidence.
    """
    features = np.array([[summary["needs_pct"], summary["wants_pct"], summary["savings_pct"]]])
    pred_label = model.predict(features)[0]
    probs = model.predict_proba(features)[0]
    confidence = float(np.max(probs)) * 100.0
    return pred_label, round(confidence, 1)


def generate_ai_advice(summary, needs_dict, wants_dict):
    """
    Rule-based AI Expert System that evaluates spending patterns
    and generates personalized financial recommendations.
    """
    advice = []
    all_expenses = {**needs_dict, **wants_dict}
    non_zero = {k: v for k, v in all_expenses.items() if v > 0}

    if summary["savings"] < 0:
        deficit = abs(summary["savings"])
        advice.append((
            "error",
            f"Budget Deficit Alert: Your expenses exceed your income by Rs. {deficit:,.0f}. "
            "Cut down non-essential spending immediately.",
        ))

    if summary["needs_pct"] > 50:
        excess = summary["total_needs"] - (0.50 * summary["income"])
        advice.append((
            "warning",
            f"High Essential Costs ({summary['needs_pct']}%): Your Needs exceed the 50% benchmark "
            f"by Rs. {excess:,.0f}. Consider optimizing fixed costs like rent or utility bills.",
        ))
    else:
        advice.append((
            "success",
            f"Essential Costs Under Control ({summary['needs_pct']}%): Well within the ideal 50% limit.",
        ))

    if summary["wants_pct"] > 30:
        excess = summary["total_wants"] - (0.30 * summary["income"])
        advice.append((
            "warning",
            f"Overspending on Wants ({summary['wants_pct']}%): You are spending Rs. {excess:,.0f} "
            "above the 30% guideline. Reducing discretionary expenses can boost your savings.",
        ))
    else:
        advice.append((
            "success",
            f"Discretionary Spending Balanced ({summary['wants_pct']}%): Within the healthy 30% limit.",
        ))

    if summary["savings_pct"] >= 20:
        advice.append((
            "success",
            f"Strong Savings Rate ({summary['savings_pct']}%): You are meeting the 20%+ savings goal. "
            f"Consider investing Rs. {summary['savings']:,.0f}/month via SIP or recurring deposits.",
        ))
    elif summary["savings"] >= 0:
        shortfall = (0.20 * summary["income"]) - summary["savings"]
        advice.append((
            "info",
            f"Low Savings Rate ({summary['savings_pct']}%): Try saving an extra Rs. {shortfall:,.0f}/month "
            "to reach the recommended 20% target.",
        ))

    if non_zero:
        top_cat = max(non_zero, key=non_zero.get)
        top_amt = non_zero[top_cat]
        share = (top_amt / summary["total_expenses"]) * 100
        advice.append((
            "info",
            f"Highest Expense Category: '{top_cat}' accounts for Rs. {top_amt:,.0f} "
            f"({share:.1f}% of your total spending).",
        ))

    return advice


def project_wealth_growth(monthly_investment, annual_return_pct, years):
    """
    Projects future wealth using NumPy vectorized SIP compound interest calculations.
    """
    years_arr = np.arange(1, years + 1)
    months_arr = years_arr * 12
    invested_arr = monthly_investment * months_arr

    monthly_rate = (annual_return_pct / 100.0) / 12.0
    if monthly_rate > 0:
        wealth_arr = (
            monthly_investment
            * (((1 + monthly_rate) ** months_arr - 1) / monthly_rate)
            * (1 + monthly_rate)
        )
    else:
        wealth_arr = invested_arr.astype(np.float64)

    return years_arr, invested_arr, wealth_arr