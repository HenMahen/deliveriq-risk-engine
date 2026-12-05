"""Step 2: Agregasi multi-tabel ke level order, rekayasa fitur T0, jarak Haversine, dan Temporal Split."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Lokasi folder input/output proyek
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")

# Batas koordinat geografis wilayah Brazil untuk menyaring outlier GPS di geolocation.csv
BRAZIL_LAT_MIN, BRAZIL_LAT_MAX = -35.0, 6.0
BRAZIL_LNG_MIN, BRAZIL_LNG_MAX = -75.0, -30.0

# Parameter smoothing Bayesian (m) agar seller/rute dengan order sedikit tidak menghasilkan rasio ekstrem
SELLER_SMOOTHING_M = 10.0
ROUTE_SMOOTHING_M = 20.0

# Daftar kolom pasca-T0 yang HARAM masuk fitur model (dijaga dengan assertion otomatis)
BLACKLISTED_COLUMNS = {
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_status",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
}

# Daftar kanonis fitur numerik & kategorikal yang dipakai seragam oleh Step 3 (train) dan Step 4 (predict)
NUMERIC_FEATURES = [
    "promised_days",
    "is_promised_anomaly",
    "approval_delay_hours",
    "shipping_limit_days",
    "item_count",
    "unique_sellers",
    "unique_products",
    "total_price",
    "total_freight_value",
    "freight_ratio",
    "total_weight_g",
    "max_weight_g",
    "total_volume_cm3",
    "total_payment_value",
    "max_payment_installments",
    "payment_count",
    "haversine_distance_km",
    "is_geo_missing",
    "is_cross_state",
    "approved_hour",
    "approved_dayofweek",
    "is_weekend_approved",
    "approved_month",
    "seller_hist_late_rate",
    "seller_hist_order_count",
    "route_hist_late_rate",
]

CATEGORICAL_FEATURES = [
    "seller_state",
    "customer_state",
    "primary_category_english",
    "primary_payment_type",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "is_late"


def haversine_km(
    lat1: np.ndarray | pd.Series | float,
    lng1: np.ndarray | pd.Series | float,
    lat2: np.ndarray | pd.Series | float,
    lng2: np.ndarray | pd.Series | float,
) -> np.ndarray:
    """Menghitung jarak garis lurus (km) antara dua titik koordinat dengan rumus Haversine."""
    earth_radius_km = 6371.0
    lat1_rad = np.radians(lat1)
    lng1_rad = np.radians(lng1)
    lat2_rad = np.radians(lat2)
    lng2_rad = np.radians(lng2)

    dlat = lat2_rad - lat1_rad
    dlng = lng2_rad - lng1_rad

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlng / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return earth_radius_km * c


def build_geo_centroids(geo_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]], int]:
    """Menghitung titik tengah (median) koordinat per kode pos dan per state setelah membuang outlier GPS."""
    # Saring titik koordinat yang berada di luar kotak wilayah Brazil (outlier GPS)
    in_brazil_mask = (
        geo_df["geolocation_lat"].between(BRAZIL_LAT_MIN, BRAZIL_LAT_MAX)
        & geo_df["geolocation_lng"].between(BRAZIL_LNG_MIN, BRAZIL_LNG_MAX)
    )
    outlier_count = int((~in_brazil_mask).sum())
    clean_geo = geo_df.loc[in_brazil_mask].copy()

    # Pakai median (bukan mean) supaya lebih tahan terhadap sisa koordinat yang melenceng
    zip_centroids = (
        clean_geo.groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"))
    )

    # Simpan juga koordinat median per state sebagai referensi ringan untuk simulasi di aplikasi Streamlit
    state_df = (
        clean_geo.groupby("geolocation_state", as_index=False)
        .agg(lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"))
    )
    state_centroids = {
        row["geolocation_state"]: {"lat": round(float(row["lat"]), 5), "lng": round(float(row["lng"]), 5)}
        for _, row in state_df.iterrows()
    }
    return zip_centroids, state_centroids, outlier_count


def aggregate_order_items(
    items_df: pd.DataFrame,
    products_df: pd.DataFrame,
    translation_df: pd.DataFrame,
    sellers_df: pd.DataFrame,
    orders_t0_df: pd.DataFrame,
) -> pd.DataFrame:
    """Mengagregasi tabel item, produk, kategori, dan seller menjadi 1 baris per order_id."""
    # Gabungkan nama kategori bahasa Inggris; jika tidak ada terjemahan pakai nama asli, jika kosong isi 'unknown'
    products = products_df.merge(translation_df, on="product_category_name", how="left")
    products["category_clean"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )
    # Hitung volume barang (cm3); tetap NaN jika salah satu dimensi kosong agar ditangani imputer Step 3
    products["item_volume_cm3"] = (
        products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
    )

    # Gabungkan item dengan detail produk, lokasi seller, dan waktu T0 (order_approved_at)
    enriched = (
        items_df.merge(
            products[["product_id", "category_clean", "product_weight_g", "item_volume_cm3"]],
            on="product_id",
            how="left",
        )
        .merge(
            sellers_df[["seller_id", "seller_zip_code_prefix", "seller_state"]],
            on="seller_id",
            how="left",
        )
        .merge(orders_t0_df[["order_id", "order_approved_at"]], on="order_id", how="inner")
    )

    # Batas waktu serah seller ke kurir (dalam hari relatif terhadap T0);
    # batasi di [0, 90] hari untuk membuang anomali ekstrem (mis. negatif atau >1000 hari)
    enriched["item_shipping_limit_days"] = (
        (enriched["shipping_limit_date"] - enriched["order_approved_at"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0, upper=90.0)

    # Agregasi numerik ke level order_id (min_count=1 menjaga nilai tetap NaN jika seluruh item di order NaN)
    num_agg = enriched.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "count"),
        unique_sellers=("seller_id", "nunique"),
        unique_products=("product_id", "nunique"),
        total_price=("price", "sum"),
        total_freight_value=("freight_value", "sum"),
        total_weight_g=("product_weight_g", lambda s: s.sum(min_count=1)),
        max_weight_g=("product_weight_g", "max"),
        total_volume_cm3=("item_volume_cm3", lambda s: s.sum(min_count=1)),
        shipping_limit_days=("item_shipping_limit_days", "min"),
    )

    # Rasio ongkir terhadap harga barang (pakai guard agar tidak pernah membagi dengan nol)
    num_agg["freight_ratio"] = num_agg["total_freight_value"] / np.maximum(num_agg["total_price"], 1e-6)

    # Tentukan seller & kategori utama secara deterministik (berdasarkan item termahal, lalu order_item_id terkecil)
    primary_items = (
        enriched.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
        .drop_duplicates(subset=["order_id"], keep="first")
        .loc[:, ["order_id", "seller_id", "seller_zip_code_prefix", "seller_state", "category_clean"]]
        .rename(
            columns={
                "seller_id": "primary_seller_id",
                "category_clean": "primary_category_english",
            }
        )
    )

    return num_agg.merge(primary_items, on="order_id", how="left")


def aggregate_payments(payments_df: pd.DataFrame) -> pd.DataFrame:
    """Mengagregasi tabel pembayaran menjadi 1 baris per order_id."""
    pay_agg = payments_df.groupby("order_id", as_index=False).agg(
        total_payment_value=("payment_value", "sum"),
        max_payment_installments=("payment_installments", "max"),
        payment_count=("payment_sequential", "count"),
    )

    # Ambil metode pembayaran utama dari baris dengan nominal pembayaran terbesar
    primary_pay = (
        payments_df.sort_values(["order_id", "payment_value", "payment_sequential"], ascending=[True, False, True])
        .drop_duplicates(subset=["order_id"], keep="first")
        .loc[:, ["order_id", "payment_type"]]
        .rename(columns={"payment_type": "primary_payment_type"})
    )
    return pay_agg.merge(primary_pay, on="order_id", how="left")


def build_order_level_dataset(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, dict[str, dict[str, float]], int]:
    """Membangun tabel fitur bersih level order pada titik waktu T0 (order_approved_at)."""
    # 1. Muat hanya tabel yang diizinkan (order_reviews, closed_deals, mql sengaja TIDAK dimuat)
    orders = pd.read_csv(
        raw_dir / "orders.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    items = pd.read_csv(raw_dir / "order_items.csv", parse_dates=["shipping_limit_date"])
    products = pd.read_csv(raw_dir / "products.csv")
    translation = pd.read_csv(raw_dir / "category_translation.csv")
    payments = pd.read_csv(raw_dir / "order_payments.csv")
    sellers = pd.read_csv(raw_dir / "sellers.csv")
    customers = pd.read_csv(raw_dir / "customers.csv")
    geo = pd.read_csv(raw_dir / "geolocation.csv")

    # 2. Saring populasi valid sesuai keputusan Step 1 (order delivered dengan tanggal lengkap)
    valid_mask = (
        (orders["order_status"] == "delivered")
        & orders["order_approved_at"].notna()
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
    )
    df = orders.loc[valid_mask].copy()

    # 3. Buat target biner lalu langsung buang kolom pasca-T0 agar tidak bisa bocor ke tahap berikutnya
    df[TARGET_COL] = (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]).astype(int)
    df = df.drop(columns=["order_delivered_carrier_date", "order_delivered_customer_date", "order_status"])

    # 4. Fitur waktu dan SLA pada titik T0 (order_approved_at)
    promised_days_raw = (df["order_estimated_delivery_date"] - df["order_approved_at"]).dt.total_seconds() / 86400.0
    # Tandai 6 anomali tanggal (promised_days <= 0) dengan flag eksplisit dan batasi minimal 0 hari
    df["is_promised_anomaly"] = (promised_days_raw <= 0).astype(int)
    df["promised_days"] = promised_days_raw.clip(lower=0.0)

    df["approval_delay_hours"] = (
        (df["order_approved_at"] - df["order_purchase_timestamp"]).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)

    # Ekstrak komponen kalender dari waktu persetujuan order (T0)
    df["approved_hour"] = df["order_approved_at"].dt.hour
    df["approved_dayofweek"] = df["order_approved_at"].dt.day_of_week
    df["is_weekend_approved"] = (df["approved_dayofweek"] >= 5).astype(int)
    df["approved_month"] = df["order_approved_at"].dt.month

    # 5. Agregasi item & pembayaran ke level order_id sebelum digabung (mencegah duplikasi baris 1-to-many)
    items_agg = aggregate_order_items(items, products, translation, sellers, df[["order_id", "order_approved_at"]])
    payments_agg = aggregate_payments(payments)

    df = (
        df.merge(
            customers[["customer_id", "customer_zip_code_prefix", "customer_state"]],
            on="customer_id",
            how="left",
        )
        .merge(items_agg, on="order_id", how="left")
        .merge(payments_agg, on="order_id", how="left")
    )

    # Isi kategori pembayaran yang kosong (1 order valid tanpa baris payment) dengan 'unknown'
    df["primary_payment_type"] = df["primary_payment_type"].fillna("unknown")
    df["primary_category_english"] = df["primary_category_english"].fillna("unknown")
    df["seller_state"] = df["seller_state"].fillna("unknown")
    df["customer_state"] = df["customer_state"].fillna("unknown")

    # 6. Hitung jarak Haversine seller-customer berdasarkan centroid kode pos (tanpa imputasi median di sini)
    zip_centroids, state_centroids, geo_outliers_removed = build_geo_centroids(geo)
    df = df.merge(
        zip_centroids.rename(
            columns={
                "geolocation_zip_code_prefix": "seller_zip_code_prefix",
                "lat": "seller_lat",
                "lng": "seller_lng",
            }
        ),
        on="seller_zip_code_prefix",
        how="left",
    ).merge(
        zip_centroids.rename(
            columns={
                "geolocation_zip_code_prefix": "customer_zip_code_prefix",
                "lat": "customer_lat",
                "lng": "customer_lng",
            }
        ),
        on="customer_zip_code_prefix",
        how="left",
    )

    df["haversine_distance_km"] = haversine_km(
        df["seller_lat"], df["seller_lng"], df["customer_lat"], df["customer_lng"]
    )
    # Flag biner agar model tahu jika koordinat kode pos tidak tersedia di geolocation.csv
    df["is_geo_missing"] = df["haversine_distance_km"].isna().astype(int)
    df["is_cross_state"] = (df["seller_state"] != df["customer_state"]).astype(int)
    df["route_pair"] = df["seller_state"].astype(str) + "_" + df["customer_state"].astype(str)

    # Buang kolom bantu koordinat & raw timestamp yang tidak lagi dibutuhkan oleh model
    df = df.drop(
        columns=[
            "customer_id",
            "seller_zip_code_prefix",
            "customer_zip_code_prefix",
            "seller_lat",
            "seller_lng",
            "customer_lat",
            "customer_lng",
            "order_purchase_timestamp",
            "order_estimated_delivery_date",
        ]
    )

    # Validasi ketat: pastikan 1 baris = 1 order unik dan tidak ada satu pun kolom blacklist yang lolos
    assert df["order_id"].is_unique, "Terdeteksi duplikasi order_id setelah join tabel!"
    leaked_cols = BLACKLISTED_COLUMNS.intersection(df.columns)
    assert not leaked_cols, f"Kolom pasca-T0 terdeteksi masuk dataset: {leaked_cols}"

    return df, state_centroids, geo_outliers_removed


def temporal_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Membagi data secara kronologis (Train / Val / Test) berdasarkan order_approved_at."""
    # Urutkan dari order paling lama ke paling baru (pakai order_id sebagai pemecah seri yang deterministik)
    ordered = df.sort_values(["order_approved_at", "order_id"], ascending=[True, True]).reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = ordered.iloc[:train_end].copy()
    val_df = ordered.iloc[train_end:val_end].copy()
    test_df = ordered.iloc[val_end:].copy()

    # Pastikan batas kronologis tidak pernah terbalik
    assert train_df["order_approved_at"].max() <= val_df["order_approved_at"].min()
    assert val_df["order_approved_at"].max() <= test_df["order_approved_at"].min()
    return train_df, val_df, test_df


def add_historical_rate_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seller_m: float = SELLER_SMOOTHING_M,
    route_m: float = ROUTE_SMOOTHING_M,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Menghitung rasio telat historis seller & rute secara bebas target leakage.

    - Di dalam Train: menggunakan expanding window masa lalu saja (kumulatif sebelum baris saat ini),
      sehingga target sebuah order TIDAK pernah bocor ke fiturnya sendiri.
    - Di Validation & Test: menggunakan tabel lookup beku hasil agregasi akhir dari Train saja,
      dengan fallback ke rata-rata global Train untuk seller/rute baru (cold-start).
    """
    prior = float(train_df[TARGET_COL].mean())

    # 1. Expanding window (hanya masa lalu) untuk data Train
    seller_past_count = train_df.groupby("primary_seller_id").cumcount()
    seller_past_late = train_df.groupby("primary_seller_id")[TARGET_COL].cumsum() - train_df[TARGET_COL]
    train_df["seller_hist_order_count"] = seller_past_count.astype(float)
    train_df["seller_hist_late_rate"] = (seller_past_late + seller_m * prior) / (seller_past_count + seller_m)

    route_past_count = train_df.groupby("route_pair").cumcount()
    route_past_late = train_df.groupby("route_pair")[TARGET_COL].cumsum() - train_df[TARGET_COL]
    train_df["route_hist_late_rate"] = (route_past_late + route_m * prior) / (route_past_count + route_m)

    # 2. Bangun tabel lookup beku dari seluruh data Train untuk dipakai di Val, Test, dan produksi (Step 4-5)
    seller_stats = train_df.groupby("primary_seller_id")[TARGET_COL].agg(count="count", late_sum="sum")
    seller_stats["smoothed_rate"] = (seller_stats["late_sum"] + seller_m * prior) / (seller_stats["count"] + seller_m)

    route_stats = train_df.groupby("route_pair")[TARGET_COL].agg(count="count", late_sum="sum")
    route_stats["smoothed_rate"] = (route_stats["late_sum"] + route_m * prior) / (route_stats["count"] + route_m)

    seller_rate_map = seller_stats["smoothed_rate"].to_dict()
    seller_count_map = seller_stats["count"].astype(float).to_dict()
    route_rate_map = route_stats["smoothed_rate"].to_dict()

    # 3. Petakan lookup Train ke Val & Test (seller/rute yang belum pernah muncul di Train otomatis pakai prior)
    for split_df in (val_df, test_df):
        split_df["seller_hist_late_rate"] = split_df["primary_seller_id"].map(seller_rate_map).fillna(prior)
        split_df["seller_hist_order_count"] = split_df["primary_seller_id"].map(seller_count_map).fillna(0.0)
        split_df["route_hist_late_rate"] = split_df["route_pair"].map(route_rate_map).fillna(prior)

    # Susun kamus lookup ringkas untuk disimpan ke artifacts/feature_lookup.json
    lookup = {
        "global_late_rate": round(prior, 6),
        "seller_smoothing_m": seller_m,
        "route_smoothing_m": route_m,
        "route_rates": {k: round(float(v), 6) for k, v in route_rate_map.items()},
        "seller_rates": {k: round(float(v), 6) for k, v in seller_rate_map.items()},
        "seller_counts": {k: int(v) for k, v in seller_count_map.items()},
    }
    return train_df, val_df, test_df, lookup


def main() -> None:
    """Menjalankan seluruh pipeline Step 2 dan menyimpan dataset olahan serta artefak lookup."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Bangun dataset fitur T0 level order
    df, state_centroids, geo_outliers_removed = build_order_level_dataset(RAW_DIR)

    # 2. Lakukan Temporal Split kronologis 70% Train / 15% Validation / 15% Test
    train_df, val_df, test_df = temporal_split(df, train_frac=0.70, val_frac=0.15)

    # 3. Hitung fitur historis seller & rute bebas leakage (expanding window Train + lookup beku)
    train_df, val_df, test_df, hist_lookup = add_historical_rate_features(train_df, val_df, test_df)

    # Simpan daftar kolom akhir (metadata + fitur model + target); buang primary_seller_id & route_pair dari fitur
    keep_cols = ["order_id", "order_approved_at"] + ALL_MODEL_FEATURES + [TARGET_COL]
    train_out = train_df[keep_cols].copy()
    val_out = val_df[keep_cols].copy()
    test_out = test_df[keep_cols].copy()

    # 4. Simpan split ke data/processed/ (diabaikan git karena *.csv)
    train_out.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_out.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_out.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # 5. Buat sample ringan 200 baris dari Test (TANPA target) untuk uji upload Batch CSV di Streamlit
    sample_test = test_out.drop(columns=[TARGET_COL]).head(200)
    sample_test.to_csv(PROCESSED_DIR / "sample_test_orders.csv", index=False)

    # 6. Simpan lookup inferensi untuk Step 4 (src/predict.py) dan Step 5 (Streamlit)
    top_categories = (
        train_out["primary_category_english"].value_counts().head(25).index.tolist()
    )
    feature_lookup = {
        **hist_lookup,
        "state_centroids": state_centroids,
        "states": sorted(state_centroids.keys()),
        "top_categories": top_categories,
        "payment_types": sorted(train_out["primary_payment_type"].dropna().unique().tolist()),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    lookup_path = ARTIFACTS_DIR / "feature_lookup.json"
    lookup_path.write_text(json.dumps(feature_lookup, indent=2), encoding="utf-8")

    # 7. Simpan ringkasan audit Step 2 untuk dokumentasi & verifikasi kualitas fitur
    def _split_meta(split_frame: pd.DataFrame) -> dict:
        return {
            "rows": int(len(split_frame)),
            "late_count": int(split_frame[TARGET_COL].sum()),
            "late_rate_pct": round(float(split_frame[TARGET_COL].mean() * 100), 2),
            "date_min": str(split_frame["order_approved_at"].min()),
            "date_max": str(split_frame["order_approved_at"].max()),
        }

    missing_after_join = {
        col: int(cnt)
        for col, cnt in df[NUMERIC_FEATURES[:-3] + CATEGORICAL_FEATURES].isna().sum().items()
        if cnt > 0
    }

    step2_summary = {
        "total_orders_processed": int(len(df)),
        "feature_count": {
            "total": len(ALL_MODEL_FEATURES),
            "numeric": len(NUMERIC_FEATURES),
            "categorical": len(CATEGORICAL_FEATURES),
        },
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "geo_outliers_removed_outside_brazil": geo_outliers_removed,
        "missing_values_left_for_step3_imputer": missing_after_join,
        "cold_start_stats": {
            "val_unseen_sellers_pct": round(
                float((~val_df["primary_seller_id"].isin(hist_lookup["seller_rates"])).mean() * 100), 2
            ),
            "test_unseen_sellers_pct": round(
                float((~test_df["primary_seller_id"].isin(hist_lookup["seller_rates"])).mean() * 100), 2
            ),
            "val_unseen_routes_pct": round(
                float((~val_df["route_pair"].isin(hist_lookup["route_rates"])).mean() * 100), 2
            ),
            "test_unseen_routes_pct": round(
                float((~test_df["route_pair"].isin(hist_lookup["route_rates"])).mean() * 100), 2
            ),
        },
        "splits": {
            "train": _split_meta(train_out),
            "val": _split_meta(val_out),
            "test": _split_meta(test_out),
        },
    }
    summary_path = ARTIFACTS_DIR / "step2_feature_summary.json"
    summary_path.write_text(json.dumps(step2_summary, indent=2), encoding="utf-8")

    print("=== DELIVERIQ STEP 2: FEATURE ENGINEERING & TEMPORAL SPLIT ===")
    print(f"Total valid orders       : {len(df):,} (1 row = 1 unique order_id)")
    print(f"Total model features     : {len(ALL_MODEL_FEATURES)} ({len(NUMERIC_FEATURES)} num, {len(CATEGORICAL_FEATURES)} cat)")
    print(f"Geo GPS outliers removed : {geo_outliers_removed}")
    print(f"Missing left for Step 3  : {missing_after_join}")
    for split_name, meta in step2_summary["splits"].items():
        print(
            f"  {split_name.upper():<5} : {meta['rows']:>6,} rows | "
            f"late={meta['late_count']:>5,} ({meta['late_rate_pct']:>5.2f}%) | "
            f"{meta['date_min']} -> {meta['date_max']}"
        )
    print(f"Cold-start unseen sellers: Val {step2_summary['cold_start_stats']['val_unseen_sellers_pct']}%, Test {step2_summary['cold_start_stats']['test_unseen_sellers_pct']}%")
    print(f"Saved processed splits   : {PROCESSED_DIR} (train.csv, val.csv, test.csv, sample_test_orders.csv)")
    print(f"Saved lookup & summary   : {lookup_path}, {summary_path}")


if __name__ == "__main__":
    main()
