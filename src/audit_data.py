"""Step 1: Audit skema tabel, populasi data, ketimpangan target, dan aturan anti-leakage T0."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

# Lokasi folder data mentah (lokal saja) dan folder output artefak audit
RAW_DIR = Path("data/raw")
ARTIFACTS_DIR = Path("artifacts")

# Daftar 9 tabel inti Olist yang relevan dengan alur order hingga pengiriman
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

# Tabel tambahan dari funnel marketing B2B (tidak dipakai untuk prediksi pengiriman)
AUXILIARY_TABLES = [
    "closed_deals.csv",
    "mql.csv",
]


def build_leakage_audit() -> dict:
    """Menyusun dokumentasi batas waktu T0 dan daftar kolom yang dilarang masuk model."""
    return {
        "prediction_cutoff_t0": {
            "column": "order_approved_at",
            "rationale": (
                "Earliest operational timestamp when payment is confirmed and fulfillment begins. "
                "Any event occurring after order_approved_at is strictly prohibited as a model feature."
            ),
        },
        "target_definition": {
            "column": "is_late",
            "rule": "1 if order_delivered_customer_date > order_estimated_delivery_date else 0",
            "population_filter": (
                "order_status == 'delivered' AND order_approved_at IS NOT NULL "
                "AND order_delivered_customer_date IS NOT NULL "
                "AND order_estimated_delivery_date IS NOT NULL"
            ),
            "selection_bias_note": (
                "Excluding non-delivered orders (shipped, canceled, unavailable, invoiced, processing) "
                "is required to observe ground-truth delivery completion, but introduces known survival/selection bias "
                "that must be documented when interpreting operational risk."
            ),
        },
        # Kolom-kolom di bawah ini baru muncul SETELAH order disetujui (pasca-T0),
        # jadi wajib dibuang agar model tidak "mencontek" informasi masa depan (data leakage).
        "blacklisted_post_t0_columns": [
            {
                "table": "orders.csv",
                "column": "order_delivered_carrier_date",
                "reason": "Post-T0 operational event (carrier pickup happens days after approval; leaks actual dispatch delay).",
                "severity": "critical",
            },
            {
                "table": "orders.csv",
                "column": "order_delivered_customer_date",
                "reason": "Direct target component used to compute is_late (100% target leakage).",
                "severity": "critical",
            },
            {
                "table": "orders.csv",
                "column": "order_status",
                "reason": "Post-T0 final lifecycle state (e.g., delivered vs canceled is unknown at approval time).",
                "severity": "high",
            },
            {
                "table": "order_reviews.csv",
                "column": "review_score",
                "reason": "Post-delivery customer rating heavily influenced by whether the shipment arrived late (reverse causality).",
                "severity": "critical",
            },
            {
                "table": "order_reviews.csv",
                "column": "review_comment_title / review_comment_message",
                "reason": "Post-delivery customer text often explicitly mentions late arrival.",
                "severity": "critical",
            },
            {
                "table": "order_reviews.csv",
                "column": "review_creation_date / review_answer_timestamp",
                "reason": "Timestamps created only after delivery/survey dispatch.",
                "severity": "critical",
            },
            {
                "table": "closed_deals.csv / mql.csv",
                "column": "all columns",
                "reason": "Marketing acquisition funnel tables with sparse seller coverage; excluded from fulfillment risk modeling.",
                "severity": "scope_exclusion",
            },
        ],
        # ID mentah tidak boleh langsung jadi fitur karena terlalu unik dan bisa bikin model menghafal (overfitting)
        "excluded_raw_identifiers": [
            "order_id",
            "customer_id",
            "customer_unique_id",
            "product_id",
            "seller_id (raw ID excluded; only train-only smoothed historical stats allowed in Step 2)",
        ],
        # Kelompok fitur yang aman dipakai karena sudah tersedia saat/sebelum T0
        "allowed_t0_feature_groups": {
            "orders_t0": [
                "order_purchase_timestamp (used for approval latency and calendar features)",
                "order_approved_at (T0 timestamp for calendar features and chronological split)",
                "order_estimated_delivery_date (used to compute promised_days relative to T0)",
            ],
            "order_items_aggregated": [
                "item_count",
                "unique_sellers",
                "unique_products",
                "total_price",
                "total_freight_value",
                "freight_ratio (total_freight_value / total_price)",
                "shipping_limit_days (min/max seller dispatch SLA relative to order_approved_at)",
            ],
            "products_aggregated": [
                "total_weight_g",
                "max_weight_g",
                "total_volume_cm3",
                "primary_category_english",
            ],
            "payments_aggregated": [
                "total_payment_value",
                "max_payment_installments",
                "primary_payment_type",
                "payment_count",
            ],
            "geography_route": [
                "seller_state",
                "customer_state",
                "is_cross_state",
                "haversine_distance_km (zip prefix centroids from geolocation.csv)",
            ],
        },
        "validation_guardrails": [
            "Aggregate order_items, products, and order_payments to order_id grain before merging to prevent 1-to-many row duplication.",
            "Split chronologically by order_approved_at (70% Train / 15% Validation / 15% Test) before fitting imputers, encoders, scalers, or historical rate features.",
            "Compute any historical seller or route late rates strictly from past/Train data with smoothing to prevent target leakage.",
        ],
    }


def audit_tables() -> dict:
    """Memeriksa jumlah baris, kolom, missing value, rasio target telat, tren bulanan, dan risiko join."""
    summary: dict[str, object] = {"tables": {}, "auxiliary_tables": {}, "population_audit": {}}

    # 1. Cek profil setiap tabel inti (jumlah baris, kolom, dan kolom yang punya nilai kosong)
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

    # 2. Catat keberadaan tabel tambahan yang sengaja tidak dipakai di model
    for filename in AUXILIARY_TABLES:
        path = RAW_DIR / filename
        if path.exists():
            df = pd.read_csv(path)
            summary["auxiliary_tables"][filename] = {
                "exists": True,
                "rows": int(len(df)),
                "cols": int(df.shape[1]),
                "used_in_model": False,
            }

    # 3. Baca tabel orders dan order_items sambil mengonversi kolom tanggal ke tipe datetime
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
    items = pd.read_csv(RAW_DIR / "order_items.csv", parse_dates=["shipping_limit_date"])

    # Hitung sebaran status order untuk melihat berapa order yang bukan 'delivered'
    status_counts = {str(k): int(v) for k, v in orders["order_status"].value_counts(dropna=False).items()}

    # 4. Saring populasi modeling: hanya order selesai (delivered) dengan tanggal T0, kirim, dan estimasi lengkap
    valid_mask = (
        (orders["order_status"] == "delivered")
        & orders["order_approved_at"].notna()
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
    )
    valid_orders = orders.loc[valid_mask].copy()

    # Definisikan target biner: 1 jika sampai ke customer melewati tanggal estimasi, 0 jika tepat waktu
    valid_orders["is_late"] = (
        valid_orders["order_delivered_customer_date"] > valid_orders["order_estimated_delivery_date"]
    ).astype(int)

    # 5. Hitung tren keterlambatan per bulan untuk mengecek ada/tidaknya pergeseran pola waktu (temporal drift)
    valid_orders["approved_month"] = valid_orders["order_approved_at"].dt.to_period("M").astype(str)
    monthly_stats = (
        valid_orders.groupby("approved_month")
        .agg(order_count=("order_id", "count"), late_count=("is_late", "sum"))
        .reset_index()
    )
    monthly_stats["late_rate_pct"] = (monthly_stats["late_count"] / monthly_stats["order_count"] * 100).round(2)

    # 6. Cek order yang berisi lebih dari 1 item atau lebih dari 1 seller (risiko duplikasi baris saat join)
    items_per_order = items.groupby("order_id").agg(
        item_count=("order_item_id", "count"),
        unique_sellers=("seller_id", "nunique"),
        unique_products=("product_id", "nunique"),
    )

    # 7. Cek kewajaran tanggal: apakah ada janji kirim <= 0 hari atau waktu approve sebelum waktu beli
    promised_days = (
        valid_orders["order_estimated_delivery_date"] - valid_orders["order_approved_at"]
    ).dt.total_seconds() / 86400.0
    approval_delay_hours = (
        valid_orders["order_approved_at"] - valid_orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 3600.0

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
        "timestamp_sanity": {
            "promised_days_non_positive": int((promised_days <= 0).sum()),
            "promised_days_median": round(float(promised_days.median()), 2),
            "approval_delay_negative": int((approval_delay_hours < 0).sum()),
            "approval_delay_median_hours": round(float(approval_delay_hours.median()), 2),
        },
        "monthly_late_rate": monthly_stats.to_dict(orient="records"),
    }
    return summary


def main() -> None:
    """Menjalankan audit Step 1 dan menyimpan hasilnya ke file JSON di folder artifacts/."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Jalankan audit skema + populasi lalu simpan ke JSON
    schema_report = audit_tables()
    schema_out = ARTIFACTS_DIR / "step1_schema_audit.json"
    schema_out.write_text(json.dumps(schema_report, indent=2), encoding="utf-8")

    # Simpan dokumentasi aturan anti-leakage T0 ke JSON terpisah (dipakai di tab diagnostik app)
    leakage_report = build_leakage_audit()
    leakage_out = ARTIFACTS_DIR / "leakage_audit.json"
    leakage_out.write_text(json.dumps(leakage_report, indent=2), encoding="utf-8")

    pop = schema_report["population_audit"]
    ts = pop["timestamp_sanity"]
    print("=== DELIVERIQ STEP 1: DATA & LEAKAGE AUDIT ===")
    print(f"Total orders               : {pop['total_orders']:,}")
    print(
        f"Valid delivered orders     : {pop['valid_delivered_orders']:,} "
        f"(dropped {pop['dropped_orders']:,} / {pop['dropped_pct']}%)"
    )
    print(f"Order status breakdown     : {pop['order_status_breakdown']}")
    print(f"Target is_late = 1         : {pop['is_late_positive_count']:,} ({pop['is_late_rate_pct']}%)")
    print(
        f"Target is_late = 0         : {pop['is_late_negative_count']:,} "
        f"({round(100 - pop['is_late_rate_pct'], 2)}%)"
    )
    print(f"Approved date range        : {pop['date_range_approved']['min']} -> {pop['date_range_approved']['max']}")
    print(f"Multi-item orders          : {pop['orders_with_multiple_items']:,} (max {pop['max_items_in_order']} items)")
    print(f"Multi-seller orders        : {pop['orders_with_multiple_sellers']:,}")
    print(
        f"Timestamp sanity           : promised_days<=0: {ts['promised_days_non_positive']} "
        f"(median {ts['promised_days_median']}d), approval_delay<0: {ts['approval_delay_negative']} "
        f"(median {ts['approval_delay_median_hours']}h)"
    )
    print(f"Saved schema audit JSON    : {schema_out}")
    print(f"Saved leakage audit JSON   : {leakage_out}")


if __name__ == "__main__":
    main()
