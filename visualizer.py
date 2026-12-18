import matplotlib.pyplot as plt
import numpy as np


def plot_expense_pie(all_expenses):
    """Plots a clean, overlap-free Pie Chart of non-zero expense categories."""
    filtered = {k: v for k, v in all_expenses.items() if v > 0}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    if not filtered:
        ax.text(0.5, 0.5, "No expenses entered", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig

    labels = list(filtered.keys())
    values = np.array(list(filtered.values()), dtype=np.float64)
    pcts = (values / np.sum(values)) * 100

    wedges, _, _ = ax.pie(
        values,
        autopct=lambda p: f"{p:.1f}%" if p >= 4 else "",
        startangle=140,
    )
    legend_labels = [f"{lbl} ({pct:.1f}%)" for lbl, pct in zip(labels, pcts)]
    ax.legend(wedges, legend_labels, title="Categories", loc="center left", bbox_to_anchor=(0.9, 0.5))
    ax.set_title("Expense Breakdown by Category", fontweight="bold")
    plt.tight_layout()
    return fig


def plot_50_30_20_comparison(summary):
    """Plots a grouped bar chart comparing Actual % vs Ideal 50/30/20 Benchmark."""
    categories = ["Needs", "Wants", "Savings"]
    actual = [summary["needs_pct"], summary["wants_pct"], summary["savings_pct"]]
    ideal = [50, 30, 20]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(x - width / 2, actual, width, label="Your Actual (%)", color="#2b7bba")
    ax.bar(x + width / 2, ideal, width, label="Ideal 50/30/20 (%)", color="#81b29a")

    ax.set_ylabel("Percentage of Income (%)")
    ax.set_title("Actual Spending vs Ideal 50/30/20 Rule", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_wealth_projection(years_arr, invested_arr, wealth_arr):
    """Plots Total Invested vs Projected Wealth over time."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(years_arr, wealth_arr / 1e5, marker="o", label="Projected Wealth", color="#2a9d8f", linewidth=2)
    ax.plot(years_arr, invested_arr / 1e5, linestyle="--", label="Total Invested", color="#e76f51", linewidth=2)
    ax.fill_between(years_arr, invested_arr / 1e5, wealth_arr / 1e5, color="#2a9d8f", alpha=0.15)

    ax.set_title("Long-Term Wealth Projection (SIP Compounding)", fontweight="bold")
    ax.set_xlabel("Years")
    ax.set_ylabel("Amount (in Lakhs Rs.)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig

def plot_confusion_matrix(cm, labels):
    """Plots the ML model's Confusion Matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.set_title("Confusion Matrix (20% Test Set)", fontweight="bold")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig


def plot_feature_importance(feature_importance_dict):
    """Plots a horizontal bar chart of Random Forest feature importances."""
    sorted_items = sorted(feature_importance_dict.items(), key=lambda x: x[1])
    names = [item[0].replace("_Pct", " (%)").replace("_", " ") for item in sorted_items]
    values = [item[1] * 100.0 for item in sorted_items]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(names, values, color="#0f766e")
    ax.set_xlabel("Importance (%)")
    ax.set_title("Random Forest Feature Importance", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig