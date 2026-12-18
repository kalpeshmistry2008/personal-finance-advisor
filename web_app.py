import io
import base64
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend for Flask web server
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, Response, redirect, url_for

from finance_logic import analyze_finances, generate_ai_advice, project_wealth_growth
from ml_model import train_and_evaluate_model, predict_user_risk, CLASS_LABELS
from visualizer import (
    plot_expense_pie,
    plot_50_30_20_comparison,
    plot_wealth_projection,
    plot_confusion_matrix,
    plot_feature_importance,
)
from data_manager import save_budget_record, load_budget_records

app = Flask(__name__)

HISTORY_FILE = "finance_history.csv"
DATASET_FILE = "data.csv"


def fig_to_base64(fig):
    """Converts a Matplotlib figure into a Base64 PNG string for HTML."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


# Train Random Forest model once at startup
print("Training Random Forest ML model on 20,000 real records...")
ML_BUNDLE = train_and_evaluate_model(DATASET_FILE)
CM_IMG = fig_to_base64(plot_confusion_matrix(ML_BUNDLE["confusion_matrix"], CLASS_LABELS))
FI_IMG = fig_to_base64(plot_feature_importance(ML_BUNDLE["feature_importance"]))
SAMPLE_ROWS = ML_BUNDLE["sample_df"].round(1).to_dict(orient="records")
SAMPLE_COLS = list(ML_BUNDLE["sample_df"].columns)
print(f"Model Ready! Test Accuracy: {ML_BUNDLE['accuracy']}%")

# Default form values
DEFAULT_FORM = {
    "income": 50000.0,
    "rent": 10000.0,
    "emi_other": 5000.0,
    "groceries": 6000.0,
    "utilities": 3000.0,
    "transport": 2500.0,
    "dining": 3000.0,
    "entertainment": 2000.0,
    "shopping": 3500.0,
    "sip_amt": 15000.0,
    "sip_rate": 12.0,
    "sip_years": 10,
}

LATEST_STATE = {}


def parse_form_data(form):
    def get_float(key, default):
        try:
            val = float(form.get(key, default))
            return max(val, 0.0)
        except (TypeError, ValueError):
            return default

    data = {
        "income": max(get_float("income", DEFAULT_FORM["income"]), 1.0),
        "rent": get_float("rent", DEFAULT_FORM["rent"]),
        "emi_other": get_float("emi_other", DEFAULT_FORM["emi_other"]),
        "groceries": get_float("groceries", DEFAULT_FORM["groceries"]),
        "utilities": get_float("utilities", DEFAULT_FORM["utilities"]),
        "transport": get_float("transport", DEFAULT_FORM["transport"]),
        "dining": get_float("dining", DEFAULT_FORM["dining"]),
        "entertainment": get_float("entertainment", DEFAULT_FORM["entertainment"]),
        "shopping": get_float("shopping", DEFAULT_FORM["shopping"]),
        "sip_amt": max(get_float("sip_amt", DEFAULT_FORM["sip_amt"]), 500.0),
        "sip_rate": max(get_float("sip_rate", DEFAULT_FORM["sip_rate"]), 1.0),
        "sip_years": max(int(get_float("sip_years", DEFAULT_FORM["sip_years"])), 1),
    }
    return data


@app.route("/", methods=["GET", "POST"])
def index():
    active_tab = request.form.get("active_tab", "budget")
    saved_msg = request.args.get("saved", "")

    if request.method == "POST":
        form_data = parse_form_data(request.form)
    else:
        form_data = LATEST_STATE.get("form_data", DEFAULT_FORM.copy())

    needs_dict = {
        "Rent / Housing": form_data["rent"],
        "EMI / Health / Education": form_data["emi_other"],
        "Groceries & Food": form_data["groceries"],
        "Bills & Utilities": form_data["utilities"],
        "Transport / Commute": form_data["transport"],
    }
    wants_dict = {
        "Dining Out": form_data["dining"],
        "Entertainment": form_data["entertainment"],
        "Shopping & Misc": form_data["shopping"],
    }

    summary = analyze_finances(form_data["income"], needs_dict, wants_dict)
    advice_list = generate_ai_advice(summary, needs_dict, wants_dict)
    risk_label, risk_conf = predict_user_risk(
        ML_BUNDLE["model"], form_data["income"], needs_dict, wants_dict
    )

    # Sync SIP amount on fresh budget calculation if not explicitly on SIP tab
    if request.method == "POST" and active_tab == "budget":
        form_data["sip_amt"] = float(int(max(summary["savings"], 1000)))

    years_arr, invested_arr, wealth_arr = project_wealth_growth(
        form_data["sip_amt"], form_data["sip_rate"], form_data["sip_years"]
    )
    sip_stats = {
        "invested": float(invested_arr[-1]),
        "gained": float(wealth_arr[-1] - invested_arr[-1]),
        "projected": float(wealth_arr[-1]),
    }

    all_expenses = {**needs_dict, **wants_dict}
    pie_img = fig_to_base64(plot_expense_pie(all_expenses))
    bar_img = fig_to_base64(plot_50_30_20_comparison(summary))
    sip_img = fig_to_base64(plot_wealth_projection(years_arr, invested_arr, wealth_arr))

    LATEST_STATE.update({
        "form_data": form_data,
        "summary": summary,
        "advice_list": advice_list,
        "risk_label": risk_label,
        "risk_conf": risk_conf,
    })

    history_records = load_budget_records(HISTORY_FILE)

    return render_template(
        "index.html",
        form_data=form_data,
        summary=summary,
        advice_list=advice_list,
        risk_label=risk_label,
        risk_conf=risk_conf,
        ml_bundle=ML_BUNDLE,
        sip_stats=sip_stats,
        pie_img=pie_img,
        bar_img=bar_img,
        sip_img=sip_img,
        cm_img=CM_IMG,
        fi_img=FI_IMG,
        sample_cols=SAMPLE_COLS,
        sample_rows=SAMPLE_ROWS,
        history_records=history_records,
        active_tab=active_tab,
        saved_msg=saved_msg,
    )


@app.route("/save-history", methods=["POST"])
def save_history():
    if "summary" in LATEST_STATE:
        save_budget_record(HISTORY_FILE, LATEST_STATE["summary"])
    return redirect(url_for("index", saved="1"))


@app.route("/download-report")
def download_report():
    if "summary" not in LATEST_STATE:
        return redirect(url_for("index"))

    s = LATEST_STATE["summary"]
    lines = [
        "AI-POWERED PERSONAL FINANCE ADVISORY REPORT",
        "=" * 50,
        f"ML Risk Classification: {LATEST_STATE['risk_label']} ({LATEST_STATE['risk_conf']}% confidence)",
        f"ML Model Test Accuracy: {ML_BUNDLE['accuracy']}% (Random Forest, 20,000 records)",
        f"Financial Health Score: {s['health_score']} / 100",
        f"Monthly Income        : Rs. {s['income']:,.0f}",
        f"Total Needs           : Rs. {s['total_needs']:,.0f} ({s['needs_pct']}%)",
        f"Total Wants           : Rs. {s['total_wants']:,.0f} ({s['wants_pct']}%)",
        f"Net Monthly Savings   : Rs. {s['savings']:,.0f} ({s['savings_pct']}%)",
        f"6-Month Emergency Fund: Rs. {s['emergency_fund_target']:,.0f}",
        "",
        "AI Recommendations:",
    ]
    for _, msg in LATEST_STATE["advice_list"]:
        lines.append(f"- {msg}")

    report_text = "\n".join(lines)
    return Response(
        report_text,
        mimetype="text/plain",
        headers={"Content-Disposition": "attachment;filename=personal_finance_report.txt"},
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)