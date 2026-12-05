"""Step 4: Modul inferensi (Single & Batch) terpisah dari UI + penjelasan SHAP lokal per order."""

from __future__ import annotations

import json
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

# Pastikan impor 'src.*' tetap aman saat dipanggil dari folder mana saja
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import shap

from src.features import (
    ALL_MODEL_FEATURES,
    BLACKLISTED_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    haversine_km,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "deliveriq_model.joblib"
LOOKUP_PATH = ARTIFACTS_DIR / "feature_lookup.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# Kolom minimal yang wajib ada pada input pengguna (kolom turunan lain bisa dihitung otomatis)
REQUIRED_MINIMAL_COLUMNS = {
    "promised_days",
    "total_price",
    "total_freight_value",
    "seller_state",
    "customer_state",
}


def _map_encoded_to_business_feature(encoded_name: str) -> str:
    """Memetakan nama kolom hasil OneHotEncoder/ColumnTransformer kembali ke nama fitur bisnis asli."""
    if encoded_name.startswith("num__"):
        return encoded_name.replace("num__", "", 1)
    if encoded_name.startswith("cat__"):
        raw = encoded_name.replace("cat__", "", 1)
        for cat_col in CATEGORICAL_FEATURES:
            if raw.startswith(f"{cat_col}_"):
                return cat_col
        return raw
    return encoded_name


@lru_cache(maxsize=1)
def load_artifacts() -> dict[str, Any]:
    """Memuat model .joblib, lookup historis, metrik default, dan SHAP TreeExplainer sekali di memori."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model tidak ditemukan di {MODEL_PATH}. Jalankan src/train.py terlebih dahulu.")
    if not LOOKUP_PATH.exists():
        raise FileNotFoundError(f"Lookup fitur tidak ditemukan di {LOOKUP_PATH}. Jalankan src/features.py terlebih dahulu.")

    pipeline = joblib.load(MODEL_PATH)
    lookup = json.loads(LOOKUP_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}

    # Siapkan SHAP TreeExplainer sekali agar penjelasan lokal per order berjalan cepat (<20 ms)
    classifier = pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(classifier)

    return {
        "pipeline": pipeline,
        "lookup": lookup,
        "metrics": metrics,
        "explainer": explainer,
        "default_threshold": float(metrics.get("recommended_threshold", 0.15)),
    }


def _estimate_state_distance(seller_state: str, customer_state: str, state_centroids: dict[str, dict[str, float]]) -> float:
    """Menghitung perkiraan jarak Haversine (km) dari centroid negara bagian jika jarak kode pos tidak diisi."""
    s_coord = state_centroids.get(str(seller_state))
    c_coord = state_centroids.get(str(customer_state))
    if not s_coord or not c_coord:
        return float("nan")
    if seller_state == customer_state:
        return 0.0
    return float(haversine_km(s_coord["lat"], s_coord["lng"], c_coord["lat"], c_coord["lng"]))


def prepare_inference_dataframe(raw_df: pd.DataFrame, lookup: dict[str, Any]) -> pd.DataFrame:
    """Memvalidasi input dan melengkapi fitur turunan T0 secara konsisten dengan src/features.py."""
    if raw_df is None or len(raw_df) == 0:
        raise ValueError("Data input kosong. Berikan minimal 1 baris order untuk diprediksi.")

    df = raw_df.copy()

    # Validasi kolom minimal wajib tersedia agar prediksi tetap bermakna secara operasional
    missing_req = sorted(REQUIRED_MINIMAL_COLUMNS - set(df.columns))
    if missing_req:
        raise ValueError(
            f"Kolom wajib berikut tidak ditemukan pada input: {', '.join(missing_req)}. "
            f"Minimal harus menyertakan: {', '.join(sorted(REQUIRED_MINIMAL_COLUMNS))}."
        )

    # Validasi nilai finansial tidak negatif (tetap izinkan NaN agar ditangani imputer jika ada)
    for non_neg_col in ("total_price", "total_freight_value"):
        numeric_vals = pd.to_numeric(df[non_neg_col], errors="coerce")
        if (numeric_vals < 0).any():
            raise ValueError(f"Nilai kolom '{non_neg_col}' tidak boleh negatif.")
        df[non_neg_col] = numeric_vals

    # Normalisasi kolom kategori utama
    df["seller_state"] = df["seller_state"].fillna("unknown").astype(str).str.upper().str.strip()
    df["customer_state"] = df["customer_state"].fillna("unknown").astype(str).str.upper().str.strip()
    if "primary_category_english" not in df.columns:
        df["primary_category_english"] = "unknown"
    else:
        df["primary_category_english"] = df["primary_category_english"].fillna("unknown").astype(str)
    if "primary_payment_type" not in df.columns:
        df["primary_payment_type"] = "credit_card"
    else:
        df["primary_payment_type"] = df["primary_payment_type"].fillna("unknown").astype(str)

    # Hitung fitur SLA & anomali tanggal yang konsisten dengan Step 2
    promised_raw = pd.to_numeric(df["promised_days"], errors="coerce")
    if "is_promised_anomaly" not in df.columns:
        df["is_promised_anomaly"] = (promised_raw <= 0).astype(int)
    df["promised_days"] = promised_raw.clip(lower=0.0)

    # Lengkapi fitur numerik opsional dengan nilai default wajar jika pengguna hanya mengisi kolom minimal
    defaults_num = {
        "approval_delay_hours": 0.5,
        "shipping_limit_days": 6.0,
        "item_count": 1.0,
        "unique_sellers": 1.0,
        "unique_products": 1.0,
        "total_weight_g": np.nan,
        "max_weight_g": np.nan,
        "total_volume_cm3": np.nan,
        "max_payment_installments": 1.0,
        "payment_count": 1.0,
        "approved_hour": 14.0,
        "approved_dayofweek": 2.0,
        "approved_month": 5.0,
    }
    for col, default_val in defaults_num.items():
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Batasi shipping_limit_days di [0, 90] hari agar konsisten dengan pembersihan anomali Step 2
    df["shipping_limit_days"] = df["shipping_limit_days"].clip(lower=0.0, upper=90.0)
    df["approval_delay_hours"] = df["approval_delay_hours"].clip(lower=0.0)

    # Hitung total_payment_value, max_weight_g, dan freight_ratio jika belum disediakan
    if "total_payment_value" not in df.columns:
        df["total_payment_value"] = df["total_price"] + df["total_freight_value"]
    else:
        df["total_payment_value"] = pd.to_numeric(df["total_payment_value"], errors="coerce")

    df["max_weight_g"] = df["max_weight_g"].fillna(df["total_weight_g"])

    if "freight_ratio" not in df.columns:
        df["freight_ratio"] = df["total_freight_value"] / np.maximum(df["total_price"].fillna(0.0), 1e-6)
    else:
        df["freight_ratio"] = pd.to_numeric(df["freight_ratio"], errors="coerce")

    # Fitur indikator akhir pekan & lintas negara bagian
    if "is_weekend_approved" not in df.columns:
        df["is_weekend_approved"] = (df["approved_dayofweek"] >= 5).astype(int)
    if "is_cross_state" not in df.columns:
        df["is_cross_state"] = (df["seller_state"] != df["customer_state"]).astype(int)

    # Estimasi jarak Haversine dari centroid negara bagian jika kolom jarak tidak disediakan
    state_centroids = lookup.get("state_centroids", {})
    if "haversine_distance_km" not in df.columns:
        df["haversine_distance_km"] = [
            _estimate_state_distance(s, c, state_centroids)
            for s, c in zip(df["seller_state"], df["customer_state"])
        ]
    else:
        df["haversine_distance_km"] = pd.to_numeric(df["haversine_distance_km"], errors="coerce")

    if "is_geo_missing" not in df.columns:
        df["is_geo_missing"] = df["haversine_distance_km"].isna().astype(int)

    # Petakan fitur historis rute & seller dari lookup beku Train (fallback ke prior global untuk cold-start)
    prior = float(lookup.get("global_late_rate", 0.0902))
    route_rates = lookup.get("route_rates", {})
    seller_rates = lookup.get("seller_rates", {})
    seller_counts = lookup.get("seller_counts", {})

    if "route_hist_late_rate" not in df.columns:
        route_keys = df["seller_state"] + "_" + df["customer_state"]
        df["route_hist_late_rate"] = route_keys.map(route_rates).fillna(prior)
    else:
        df["route_hist_late_rate"] = pd.to_numeric(df["route_hist_late_rate"], errors="coerce").fillna(prior)

    if "seller_hist_late_rate" not in df.columns:
        if "seller_id" in df.columns:
            df["seller_hist_late_rate"] = df["seller_id"].astype(str).map(seller_rates).fillna(prior)
        else:
            df["seller_hist_late_rate"] = prior
    else:
        df["seller_hist_late_rate"] = pd.to_numeric(df["seller_hist_late_rate"], errors="coerce").fillna(prior)

    if "seller_hist_order_count" not in df.columns:
        if "seller_id" in df.columns:
            df["seller_hist_order_count"] = df["seller_id"].astype(str).map(seller_counts).fillna(0.0)
        else:
            df["seller_hist_order_count"] = 0.0
    else:
        df["seller_hist_order_count"] = pd.to_numeric(df["seller_hist_order_count"], errors="coerce").fillna(0.0)

    # Ambil HANYA 30 fitur resmi T0 (otomatis mengabaikan kolom liar atau kolom pasca-T0 bila ikut ter-upload)
    model_df = df[ALL_MODEL_FEATURES].copy()
    assert not BLACKLISTED_COLUMNS.intersection(model_df.columns), "Kolom terlarang pasca-T0 terdeteksi!"
    return model_df


def classify_risk_tier(prob: float, threshold: float) -> str:
    """Mengelompokkan probabilitas risiko ke kategori Low / Medium / High berdasarkan threshold operasional."""
    medium_cutoff = max(0.05, threshold * 0.6)
    if prob >= threshold:
        return "High Risk"
    if prob >= medium_cutoff:
        return "Medium Risk"
    return "Low Risk"


# Pemetaan nama fitur teknis ke frasa bahasa Indonesia yang mudah dipahami tim operasional
FEATURE_ACTION_HINTS_ID = {
    "promised_days": "janji waktu tiba yang terlalu singkat",
    "haversine_distance_km": "jarak pengiriman yang jauh",
    "route_hist_late_rate": "rute ini sering mengalami keterlambatan",
    "seller_hist_late_rate": "riwayat keterlambatan penjual",
    "shipping_limit_days": "batas waktu serah barang ke kurir",
    "total_freight_value": "beban biaya pengiriman",
    "freight_ratio": "rasio ongkir terhadap harga barang",
    "total_weight_g": "berat total paket",
    "max_weight_g": "berat barang utama",
    "total_volume_cm3": "ukuran volume paket",
    "approved_month": "pola kepadatan di bulan ini",
    "customer_state": "wilayah tujuan pengiriman",
    "seller_state": "wilayah asal penjual",
    "is_cross_state": "pengiriman lintas provinsi",
    "approval_delay_hours": "jeda waktu persetujuan pesanan",
    "item_count": "banyaknya barang dalam satu pesanan",
    "unique_sellers": "pesanan melibatkan lebih dari satu penjual",
    "primary_category_english": "kategori produk",
    "primary_payment_type": "metode pembayaran",
}


def recommend_operational_action(risk_tier: str, top_drivers: list[dict[str, Any]] | None = None) -> str:
    """Memberikan saran tindak lanjut operasional dengan bahasa sederhana sesuai tingkat risiko."""
    if risk_tier == "High Risk":
        driver_hint = ""
        if top_drivers:
            positive_drivers = [
                FEATURE_ACTION_HINTS_ID.get(d["feature"], d["feature"])
                for d in top_drivers
                if d["shap_value"] > 0
            ][:2]
            if positive_drivers:
                driver_hint = f" Perlu perhatian khusus pada: {', '.join(positive_drivers)}."
        return (
            "Segera tindak lanjuti sebelum paket dikirim: hubungi penjual agar barang siap "
            "diambil kurir hari ini, pertimbangkan layanan kirim yang lebih cepat, dan beri "
            f"kabar awal ke pembeli jika waktu tiba berpotensi mundur.{driver_hint}"
        )
    if risk_tier == "Medium Risk":
        return (
            "Pantau secara berkala: pastikan penjual sudah menyerahkan paket ke kurir "
            "maksimal 2 hari setelah pesanan disetujui."
        )
    return "Aman diproses normal, belum perlu penanganan khusus dari tim operasional."


def _compute_local_shap(
    pipeline: Any,
    explainer: Any,
    single_row_df: pd.DataFrame,
    top_k: int = 5,
) -> tuple[float, list[dict[str, Any]]]:
    """Menghitung kontribusi SHAP lokal untuk 1 order dan mengelompokkannya ke nama fitur bisnis."""
    preprocessor = pipeline.named_steps["preprocessor"]
    X_trans = preprocessor.transform(single_row_df)
    feature_names = list(preprocessor.get_feature_names_out())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        shap_vals = explainer.shap_values(X_trans)

    # Normalisasi bentuk array SHAP untuk kelas positif (is_late = 1)
    if isinstance(shap_vals, list):
        row_shap = np.asarray(shap_vals[1])[0]
        base_val = float(np.asarray(explainer.expected_value)[1])
    elif np.ndim(shap_vals) == 3:
        row_shap = np.asarray(shap_vals[0, :, 1])
        expected = explainer.expected_value
        base_val = float(expected[1] if np.ndim(expected) > 0 else expected)
    else:
        row_shap = np.asarray(shap_vals)[0]
        expected = explainer.expected_value
        base_val = float(expected[0] if np.ndim(expected) > 0 else expected)

    # Gabungkan kontribusi kolom one-hot ke fitur bisnis induknya
    grouped: dict[str, float] = {}
    for idx, enc_name in enumerate(feature_names):
        biz_name = _map_encoded_to_business_feature(enc_name)
        grouped[biz_name] = grouped.get(biz_name, 0.0) + float(row_shap[idx])

    raw_row = single_row_df.iloc[0]
    drivers = []
    for biz_name, contrib in grouped.items():
        raw_val = raw_row[biz_name] if biz_name in raw_row else None
        if isinstance(raw_val, (np.floating, float)):
            clean_val: Any = None if np.isnan(raw_val) else round(float(raw_val), 4)
        elif isinstance(raw_val, (np.integer, int)):
            clean_val = int(raw_val)
        else:
            clean_val = str(raw_val)

        drivers.append(
            {
                "feature": biz_name,
                "feature_value": clean_val,
                "shap_value": round(float(contrib), 5),
                "direction": "Menaikkan Risiko" if contrib >= 0 else "Menurunkan Risiko",
            }
        )

    drivers.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return round(base_val, 5), drivers[:top_k]


def predict_single(order_input: dict[str, Any], threshold: float | None = None) -> dict[str, Any]:
    """Memprediksi risiko keterlambatan 1 order pada titik T0 lengkap dengan Top-5 driver SHAP lokal."""
    if not isinstance(order_input, dict) or len(order_input) == 0:
        raise ValueError("Input order tunggal harus berupa dictionary yang tidak kosong.")

    bundle = load_artifacts()
    used_threshold = bundle["default_threshold"] if threshold is None else float(threshold)
    if not (0.0 < used_threshold < 1.0):
        raise ValueError("Threshold keputusan harus berada di rentang (0, 1).")

    model_df = prepare_inference_dataframe(pd.DataFrame([order_input]), bundle["lookup"])
    risk_score = float(bundle["pipeline"].predict_proba(model_df)[0, 1])
    risk_tier = classify_risk_tier(risk_score, used_threshold)
    predicted_late = int(risk_score >= used_threshold)

    base_value, top_drivers = _compute_local_shap(bundle["pipeline"], bundle["explainer"], model_df, top_k=5)
    action = recommend_operational_action(risk_tier, top_drivers)

    return {
        "risk_score": round(risk_score, 5),
        "risk_pct": round(risk_score * 100, 2),
        "threshold_used": round(used_threshold, 2),
        "predicted_late": predicted_late,
        "risk_tier": risk_tier,
        "recommended_action": action,
        "shap_base_value": base_value,
        "top_shap_drivers": top_drivers,
        "derived_features": {
            "haversine_distance_km": None
            if pd.isna(model_df.loc[0, "haversine_distance_km"])
            else round(float(model_df.loc[0, "haversine_distance_km"]), 1),
            "freight_ratio": round(float(model_df.loc[0, "freight_ratio"]), 4),
            "is_cross_state": int(model_df.loc[0, "is_cross_state"]),
            "route_hist_late_rate": round(float(model_df.loc[0, "route_hist_late_rate"]), 4),
            "seller_hist_late_rate": round(float(model_df.loc[0, "seller_hist_late_rate"]), 4),
        },
    }


def predict_batch(df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Memprediksi risiko keterlambatan secara massal (Batch CSV) dengan validasi skema otomatis."""
    bundle = load_artifacts()
    used_threshold = bundle["default_threshold"] if threshold is None else float(threshold)
    if not (0.0 < used_threshold < 1.0):
        raise ValueError("Threshold keputusan harus berada di rentang (0, 1).")

    model_df = prepare_inference_dataframe(df, bundle["lookup"])
    probs = bundle["pipeline"].predict_proba(model_df)[:, 1]

    result = df.copy().reset_index(drop=True)
    result["risk_score"] = np.round(probs, 5)
    result["risk_pct"] = np.round(probs * 100, 2)
    result["predicted_late"] = (probs >= used_threshold).astype(int)
    result["risk_tier"] = [classify_risk_tier(float(p), used_threshold) for p in probs]
    result["recommended_action"] = [recommend_operational_action(tier) for tier in result["risk_tier"]]
    return result


if __name__ == "__main__":
    # Contoh uji cepat (smoke test) dari terminal
    sample_order = {
        "promised_days": 14.0,
        "total_price": 180.0,
        "total_freight_value": 42.0,
        "seller_state": "SP",
        "customer_state": "BA",
        "primary_category_english": "bed_bath_table",
        "primary_payment_type": "credit_card",
        "total_weight_g": 2400.0,
        "approved_month": 7,
    }
    output = predict_single(sample_order)
    print(json.dumps(output, indent=2, ensure_ascii=False))
