"""Step 4: Unit test untuk memastikan validasi skema, aturan anti-leakage, dan konsistensi prediksi."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Pastikan folder root proyek terdaftar di sys.path agar impor src.* selalu konsisten
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import ALL_MODEL_FEATURES, BLACKLISTED_COLUMNS
from src.predict import load_artifacts, predict_batch, predict_single

SAMPLE_CSV_PATH = ROOT_DIR / "data" / "processed" / "sample_test_orders.csv"


def _make_valid_order(**overrides) -> dict:
    """Membuat contoh 1 order valid pada titik T0 untuk kebutuhan pengujian."""
    base = {
        "promised_days": 18.0,
        "total_price": 150.0,
        "total_freight_value": 28.5,
        "seller_state": "SP",
        "customer_state": "RJ",
        "primary_category_english": "health_beauty",
        "primary_payment_type": "credit_card",
        "total_weight_g": 1200.0,
        "total_volume_cm3": 6000.0,
        "shipping_limit_days": 5.0,
        "approved_month": 6,
    }
    base.update(overrides)
    return base


def test_single_prediction_returns_valid_probability_and_shap() -> None:
    """Pastikan prediksi tunggal mengembalikan probabilitas [0, 1], kategori risiko, dan 5 driver SHAP."""
    result = predict_single(_make_valid_order())

    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["risk_tier"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert result["predicted_late"] in {0, 1}
    assert isinstance(result["recommended_action"], str) and len(result["recommended_action"]) > 10

    drivers = result["top_shap_drivers"]
    assert len(drivers) == 5
    for driver in drivers:
        assert driver["feature"] in ALL_MODEL_FEATURES
        assert isinstance(driver["shap_value"], float)
        assert driver["direction"] in {"Menaikkan Risiko", "Menurunkan Risiko"}


def test_single_prediction_custom_threshold_changes_label_not_score() -> None:
    """Mengubah threshold harus memengaruhi keputusan biner tetapi TIDAK mengubah skor probabilitas mentah."""
    order = _make_valid_order()
    low_thr = predict_single(order, threshold=0.01)
    high_thr = predict_single(order, threshold=0.99)

    assert low_thr["risk_score"] == high_thr["risk_score"]
    assert low_thr["predicted_late"] == 1
    assert low_thr["risk_tier"] == "High Risk"
    assert high_thr["predicted_late"] == 0
    assert high_thr["risk_tier"] == "Low Risk"


def test_single_prediction_handles_unseen_category_and_cold_start_seller() -> None:
    """Kategori baru dan seller cold-start tidak boleh membuat pipeline crash dan harus jatuh ke prior Train."""
    bundle = load_artifacts()
    prior = round(float(bundle["lookup"]["global_late_rate"]), 4)

    order = _make_valid_order(
        primary_category_english="brand_new_unseen_category_xyz",
        seller_id="unseen_cold_start_seller_999",
    )
    result = predict_single(order)

    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["derived_features"]["seller_hist_late_rate"] == prior


def test_single_prediction_computes_haversine_from_state_centroids() -> None:
    """Jika jarak tidak diberikan, fitur Haversine harus dihitung otomatis dari centroid state."""
    same_state = predict_single(_make_valid_order(seller_state="SP", customer_state="SP"))
    cross_state = predict_single(_make_valid_order(seller_state="SP", customer_state="AM"))

    assert same_state["derived_features"]["is_cross_state"] == 0
    assert same_state["derived_features"]["haversine_distance_km"] == 0.0
    assert cross_state["derived_features"]["is_cross_state"] == 1
    assert cross_state["derived_features"]["haversine_distance_km"] > 2000.0


def test_single_prediction_rejects_invalid_inputs() -> None:
    """Input kosong, kolom wajib hilang, harga negatif, atau threshold ilegal wajib melempar ValueError."""
    with pytest.raises(ValueError):
        predict_single({})

    with pytest.raises(ValueError, match="Kolom wajib"):
        predict_single({"seller_state": "SP", "customer_state": "RJ"})

    with pytest.raises(ValueError, match="tidak boleh negatif"):
        predict_single(_make_valid_order(total_price=-50.0))

    with pytest.raises(ValueError, match="Threshold"):
        predict_single(_make_valid_order(), threshold=1.2)


def test_batch_prediction_on_sample_test_csv() -> None:
    """Prediksi batch pada 200 baris sample_test_orders.csv harus menghasilkan 200 skor valid tanpa NaN."""
    assert SAMPLE_CSV_PATH.exists(), f"File sample tidak ditemukan: {SAMPLE_CSV_PATH}"
    sample_df = pd.read_csv(SAMPLE_CSV_PATH)
    out = predict_batch(sample_df)

    assert len(out) == len(sample_df) == 200
    assert out["risk_score"].notna().all()
    assert ((out["risk_score"] >= 0.0) & (out["risk_score"] <= 1.0)).all()
    assert set(out["risk_tier"].unique()).issubset({"Low Risk", "Medium Risk", "High Risk"})


def test_batch_prediction_handles_missing_numeric_values() -> None:
    """Batch CSV dengan nilai NaN pada berat/jarak harus tetap bisa diprediksi oleh imputer Train."""
    batch_df = pd.DataFrame(
        [
            _make_valid_order(total_weight_g=np.nan, total_volume_cm3=np.nan, haversine_distance_km=np.nan),
            _make_valid_order(seller_state="RJ", customer_state="BA", total_weight_g=np.nan),
        ]
    )
    out = predict_batch(batch_df)

    assert len(out) == 2
    assert out["risk_score"].notna().all()


def test_batch_prediction_rejects_empty_or_bad_schema() -> None:
    """Batch DataFrame kosong atau salah skema harus ditolak dengan pesan ValueError yang jelas."""
    with pytest.raises(ValueError, match="kosong"):
        predict_batch(pd.DataFrame())

    bad_df = pd.DataFrame([{"foo": 1, "bar": 2}])
    with pytest.raises(ValueError, match="Kolom wajib"):
        predict_batch(bad_df)


def test_loaded_model_excludes_blacklisted_post_t0_columns() -> None:
    """Pastikan tidak ada satu pun kolom pasca-T0 yang masuk ke fitur model terlatih."""
    bundle = load_artifacts()
    model_features = set(bundle["pipeline"].feature_names_in_)

    assert model_features == set(ALL_MODEL_FEATURES)
    assert BLACKLISTED_COLUMNS.isdisjoint(model_features)
