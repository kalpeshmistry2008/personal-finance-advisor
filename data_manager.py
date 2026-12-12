import csv
import os
from datetime import datetime

FIELDNAMES = [
    "date",
    "income",
    "total_needs",
    "total_wants",
    "savings",
    "savings_rate",
    "health_score",
]


def save_budget_record(filepath, summary):
    """Appends a monthly budget summary to a CSV file."""
    file_exists = os.path.isfile(filepath)
    row = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "income": round(summary["income"], 2),
        "total_needs": round(summary["total_needs"], 2),
        "total_wants": round(summary["total_wants"], 2),
        "savings": round(summary["savings"], 2),
        "savings_rate": round(summary["savings_pct"], 2),
        "health_score": summary["health_score"],
    }

    with open(filepath, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_budget_records(filepath):
    """Loads saved budget records from the CSV file."""
    if not os.path.isfile(filepath):
        return []

    records = []
    with open(filepath, mode="r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            records.append(row)
    return records