import streamlit as st
import matplotlib.pyplot as plt

from finance_logic import analyze_finances, generate_ai_advice, project_wealth_growth
from visualizer import plot_expense_pie, plot_50_30_20_comparison, plot_wealth_projection
from data_manager import save_budget_record, load_budget_records

HISTORY_FILE = "finance_history.csv"

st.set_page_config(page_title="AI Personal Finance Advisor", layout="wide")
st.title("AI-Powered Personal Finance Advisor")
st.caption("Smart 50/30/20 Budget Analysis, Financial Health Scoring & Wealth Projection")

# ---------------- SIDEBAR INPUTS ----------------
st.sidebar.header("Monthly Financial Inputs (Rs.)")
income = st.sidebar.number_input("Monthly Income", min_value=1000, max_value=10000000, value=50000, step=1000)

st.sidebar.subheader("Needs (Essential Expenses)")
needs_dict = {
    "Rent / Housing": st.sidebar.number_input("Rent / Housing", min_value=0, value=12000, step=500),
    "Groceries & Food": st.sidebar.number_input("Groceries & Food", min_value=0, value=6000, step=500),
    "Bills & Utilities": st.sidebar.number_input("Bills & Utilities", min_value=0, value=3000, step=500),
    "Transport": st.sidebar.number_input("Transport / Commute", min_value=0, value=2500, step=500),
}

st.sidebar.subheader("Wants (Lifestyle Expenses)")
wants_dict = {
    "Dining Out": st.sidebar.number_input("Dining Out", min_value=0, value=4000, step=500),
    "Shopping": st.sidebar.number_input("Shopping", min_value=0, value=5000, step=500),
    "Entertainment": st.sidebar.number_input("Entertainment & Subscriptions", min_value=0, value=2000, step=500),
    "Other Wants": st.sidebar.number_input("Other Wants", min_value=0, value=1500, step=500),
}

# Run analysis
summary = analyze_finances(income, needs_dict, wants_dict)
advice_list = generate_ai_advice(summary, needs_dict, wants_dict)
all_expenses = {**needs_dict, **wants_dict}

# ---------------- TOP KPI METRICS ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Monthly Income", f"Rs. {summary['income']:,.0f}")
c2.metric("Total Expenses", f"Rs. {summary['total_expenses']:,.0f}")
c3.metric("Net Savings", f"Rs. {summary['savings']:,.0f}", f"{summary['savings_pct']}%")
c4.metric("Financial Health Score", f"{summary['health_score']} / 100")

st.divider()

# ---------------- MAIN TABS ----------------
tab1, tab2, tab3 = st.tabs(["Budget Analysis & AI Advice", "Wealth & SIP Projector", "History & Report"])

with tab1:
    col_left, col_right = st.columns(2)
    with col_left:
        fig1 = plot_expense_pie(all_expenses)
        st.pyplot(fig1)
        plt.close(fig1)

    with col_right:
        fig2 = plot_50_30_20_comparison(summary)
        st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("AI Financial Recommendations")
    for level, msg in advice_list:
        if level == "error":
            st.error(msg)
        elif level == "warning":
            st.warning(msg)
        elif level == "success":
            st.success(msg)
        else:
            st.info(msg)

    st.caption(f"Recommended 6-Month Emergency Fund Target: Rs. {summary['emergency_fund_target']:,.0f}")

with tab2:
    st.subheader("Future Wealth & SIP Growth Predictor")
    default_sip = int(max(summary["savings"], 1000))

    p1, p2, p3 = st.columns(3)
    monthly_inv = p1.number_input("Monthly Investment (Rs.)", min_value=500, value=default_sip, step=500)
    annual_rate = p2.slider("Expected Annual Return (%)", min_value=4.0, max_value=18.0, value=12.0, step=0.5)
    years = p3.slider("Investment Horizon (Years)", min_value=1, max_value=30, value=10)

    years_arr, invested_arr, wealth_arr = project_wealth_growth(monthly_inv, annual_rate, years)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Amount Invested", f"Rs. {invested_arr[-1]:,.0f}")
    m2.metric("Estimated Wealth Gained", f"Rs. {wealth_arr[-1] - invested_arr[-1]:,.0f}")
    m3.metric(f"Projected Value ({years} Yrs)", f"Rs. {wealth_arr[-1]:,.0f}")

    fig3 = plot_wealth_projection(years_arr, invested_arr, wealth_arr)
    st.pyplot(fig3)
    plt.close(fig3)

with tab3:
    st.subheader("Save & Export Financial Summary")
    if st.button("Save Current Analysis to History (CSV)"):
        save_budget_record(HISTORY_FILE, summary)
        st.success(f"Record saved to '{HISTORY_FILE}'.")

    report_lines = [
        "AI-POWERED PERSONAL FINANCE ADVISORY REPORT",
        "=" * 48,
        f"Monthly Income        : Rs. {summary['income']:,.0f}",
        f"Total Needs           : Rs. {summary['total_needs']:,.0f} ({summary['needs_pct']}%)",
        f"Total Wants           : Rs. {summary['total_wants']:,.0f} ({summary['wants_pct']}%)",
        f"Net Monthly Savings   : Rs. {summary['savings']:,.0f} ({summary['savings_pct']}%)",
        f"Financial Health Score: {summary['health_score']} / 100",
        f"6-Month Emergency Fund: Rs. {summary['emergency_fund_target']:,.0f}",
        "",
        "AI Recommendations:",
    ]
    for _, msg in advice_list:
        report_lines.append(f"- {msg}")

    report_text = "\n".join(report_lines)
    st.download_button(
        label="Download Advisory Report (.txt)",
        data=report_text,
        file_name="personal_finance_report.txt",
        mime="text/plain",
    )

    st.subheader("Saved Budget History")
    records = load_budget_records(HISTORY_FILE)
    if records:
        st.table(records)
    else:
        st.info("No saved records yet. Click the button above to save your first analysis.")