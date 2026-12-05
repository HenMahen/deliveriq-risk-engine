"""Step 1: Schema, population, target imbalance, and T0 leakage audit for raw Olist CSVs."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
ARTIFACTS_DIR = Path("artifacts")

CORE_TABLES = [
    "orders.csv",
    "order_items.csv",
    "order_payments.csv",
    "order_reviews.csv",
    "products.csv",
    "sellers.csv",
    "customers.csv",
    "geolocation.csv",
    "category_translation.csv",
]


def audit_tables() -> dict:
    """Inspect row counts, columns, nulls, target distribution, and join keys."""
    summary: dict[str, object] = {"tables": {}, "population_audit": {}}

    for filename in CORE_TABLES:
        path = RAW_DIR / filename
        if not path.exists():
            summary["tables"][filename] = {"exists": False}
            continue
        df = pd.read_csv(path)
        null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
        summary["tables"][filename] = {
            "exists": True,
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "columns": list(df.columns),
            "null_counts": null_counts,
        }

    orders = pd.read_csv(
        RAW_DIR / "orders.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    items = pd.read_csv(RAW_DIR / "order_items.csv")

    status_counts = {str(k): int(v) for k, v in orders["order_status"].value_counts(dropna=False).items()}

    # Modeling population: delivered orders with non-null T0 (order_approved_at) and actual delivery date
    valid_mask = (
        (orders["order_status"] == "delivered")
        & orders["order_approved_at"].notna()
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
    )
    valid_orders = orders.loc[valid_mask].copy()
    valid_orders["is_late"] = (
        valid_orders["order_delivered_customer_date"] > valid_orders["order_estimated_delivery_date"]
    ).astype(int)

    # Check multi-item orders and multi-seller orders
    items_per_order = items.groupby("order_id").agg(
        item_count=("order_item_id", "count"),
        unique_sellers=("seller_id", "nunique"),
        unique_products=("product_id", "nunique"),
    )

    late_rate = float(valid_orders["is_late"].mean())
    summary["population_audit"] = {
        "total_orders": int(len(orders)),
        "order_status_breakdown": status_counts,
        "valid_delivered_orders": int(len(valid_orders)),
        "dropped_orders": int(len(orders) - len(valid_orders)),
        "dropped_pct": round(float((len(orders) - len(valid_orders)) / len(orders) * 100), 2),
        "is_late_positive_count": int(valid_orders["is_late"].sum()),
        "is_late_negative_count": int((1 - valid_orders["is_late"]).sum()),
        "is_late_rate_pct": round(late_rate * 100, 2),
        "date_range_purchase": {
            "min": str(valid_orders["order_purchase_timestamp"].min()),
            "max": str(valid_orders["order_purchase_timestamp"].max()),
        },
        "date_range_approved": {
            "min": str(valid_orders["order_approved_at"].min()),
            "max": str(valid_orders["order_approved_at"].max()),
        },
        "orders_with_multiple_items": int((items_per_order["item_count"] > 1).sum()),
        "orders_with_multiple_sellers": int((items_per_order["unique_sellers"] > 1).sum()),
        "max_items_in_order": int(items_per_order["item_count"].max()),
        "valid_orders_missing_items": int(
            (~valid_orders["order_id"].isin(items["order_id"])).sum()
        ),
    }
    return summary


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report = audit_tables()
    out_path = ARTIFACTS_DIR / "step1_schema_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    pop = report["population_audit"]
    print("=== DELIVERIQ STEP 1: DATA & LEAKAGE AUDIT ===")
    print(f"Total orders           : {pop['total_orders']:,}")
    print(f"Valid delivered orders : {pop['valid_delivered_orders']:,} (dropped {pop['dropped_orders']:,} / {pop['dropped_pct']}%)")
    print(f"Order status breakdown : {pop['order_status_breakdown']}")
    print(f"Target is_late = 1     : {pop['is_late_positive_count']:,} ({pop['is_late_rate_pct']}%)")
    print(f"Target is_late = 0     : {pop['is_late_negative_count']:,} ({round(100 - pop['is_late_rate_pct'], 2)}%)")
    print(f"Approved date range    : {pop['date_range_approved']['min']} -> {pop['date_range_approved']['max']}")
    print(f"Multi-item orders      : {pop['orders_with_multiple_items']:,} (max {pop['max_items_in_order']} items)")
    print(f"Multi-seller orders    : {pop['orders_with_multiple_sellers']:,}")
    print(f"Saved detailed JSON to : {out_path}")


if __name__ == "__main__":
    main()
