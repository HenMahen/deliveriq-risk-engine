"""Step 5 (Backend): REST API FastAPI untuk serving model DeliverIQ, simulator threshold, dan diagnostik."""

from __future__ import annotations

import io
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

# Pastikan impor modul 'src.*' selalu berhasil saat server dijalankan dari root proyek
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predict import load_artifacts, predict_batch, predict_single

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SAMPLE_CSV_PATH = ROOT_DIR / "data" / "processed" / "sample_test_orders.csv"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"

app = FastAPI(
    title="DeliverIQ Risk Engine API",
    description="REST API prediksi risiko keterlambatan pengiriman pada titik T0 (order_approved_at) lengkap dengan SHAP lokal.",
    version="1.0.0",
)

# Izinkan akses dari dev server Vite (localhost:5173) maupun deployment terpisah
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SingleOrderRequest(BaseModel):
    """Skema validasi input JSON untuk prediksi 1 order pada titik T0."""

    promised_days: float = Field(..., ge=0.0, le=180.0, description="Estimasi SLA pengiriman (hari)")
    total_price: float = Field(..., ge=0.0, description="Total harga barang (BRL)")
    total_freight_value: float = Field(..., ge=0.0, description="Total biaya ongkir (BRL)")
    seller_state: str = Field(..., min_length=2, max_length=10, description="Kode negara bagian seller (mis. SP)")
    customer_state: str = Field(..., min_length=2, max_length=10, description="Kode negara bagian customer (mis. BA)")
    primary_category_english: str = Field(default="bed_bath_table", description="Kategori produk utama")
    primary_payment_type: str = Field(default="credit_card", description="Metode pembayaran utama")
    total_weight_g: float | None = Field(default=1200.0, ge=0.0, description="Berat paket total (gram)")
    total_volume_cm3: float | None = Field(default=6000.0, ge=0.0, description="Volume paket total (cm3)")
    shipping_limit_days: float = Field(default=6.0, ge=0.0, le=90.0, description="Batas hari serah seller ke kurir")
    item_count: int = Field(default=1, ge=1, le=50, description="Jumlah item dalam order")
    unique_sellers: int = Field(default=1, ge=1, le=10, description="Jumlah seller unik dalam order")
    approval_delay_hours: float = Field(default=0.5, ge=0.0, description="Jeda beli ke approve (jam)")
    max_payment_installments: int = Field(default=1, ge=1, le=24, description="Jumlah cicilan maksimum")
    approved_hour: int = Field(default=14, ge=0, le=23, description="Jam order disetujui (0-23)")
    approved_dayofweek: int = Field(default=2, ge=0, le=6, description="Hari disetujui (0=Senin, 6=Minggu)")
    approved_month: int = Field(default=7, ge=1, le=12, description="Bulan order disetujui (1-12)")
    haversine_distance_km: float | None = Field(default=None, ge=0.0, description="Jarak opsional (km); otomatis dihitung jika kosong")
    seller_id: str | None = Field(default=None, description="ID seller opsional untuk cek riwayat historis")
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0, description="Threshold keputusan opsional (default dari Validation)")


@lru_cache(maxsize=1)
def _load_json_artifact(filename: str) -> dict[str, Any]:
    """Memuat file JSON artefak sekali di memori agar respons endpoint diagnostik cepat."""
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_simulator_payload() -> dict[str, Any]:
    """Menyiapkan data Test Set (14.469 order) dalam format ringkas untuk slider threshold 60fps di browser."""
    pred_path = ARTIFACTS_DIR / "test_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"File prediksi Test tidak ditemukan: {pred_path}")

    df = pd.read_csv(pred_path)
    # Urutkan berdasarkan probabilitas tertinggi agar tabel inspeksi langsung menampilkan order paling berisiko
    top_orders = (
        df.sort_values("y_prob", ascending=False)
        .head(250)
        .fillna({"haversine_distance_km": -1})
        .to_dict(orient="records")
    )

    metrics = _load_json_artifact("metrics.json")
    return {
        "total_orders": int(len(df)),
        "total_actual_late": int(df["y_true"].sum()),
        "base_late_rate_pct": round(float(df["y_true"].mean() * 100), 2),
        "recommended_threshold": float(metrics.get("recommended_threshold", 0.15)),
        # Array tipis y_true dan y_prob dikirim sekali agar kalkulasi Confusion Matrix di frontend berjalan instan
        "y_true": df["y_true"].astype(int).tolist(),
        "y_prob": df["y_prob"].round(4).tolist(),
        "top_orders": top_orders,
    }


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Mengecek status kesiapan model dan konfigurasi default."""
    bundle = load_artifacts()
    return {
        "status": "ok",
        "selected_model": bundle["metrics"].get("selected_model", "hist_gbdt"),
        "default_threshold": bundle["default_threshold"],
    }


@app.get("/api/metadata")
def get_metadata() -> dict[str, Any]:
    """Mengembalikan daftar state, kategori populer, metode bayar, dan preset skenario untuk form UI."""
    lookup = _load_json_artifact("feature_lookup.json")
    metrics = _load_json_artifact("metrics.json")
    return {
        "states": lookup.get("states", []),
        "top_categories": lookup.get("top_categories", []),
        "payment_types": lookup.get("payment_types", []),
        "global_late_rate": lookup.get("global_late_rate", 0.0902),
        "default_threshold": float(metrics.get("recommended_threshold", 0.15)),
        "presets": [
            {
                "id": "high_risk_long_haul",
                "label": "Risiko Tinggi: Jarak Jauh (SP → BA, 14 hari)",
                "payload": {
                    "promised_days": 14.0,
                    "total_price": 180.0,
                    "total_freight_value": 42.0,
                    "seller_state": "SP",
                    "customer_state": "BA",
                    "primary_category_english": "bed_bath_table",
                    "primary_payment_type": "credit_card",
                    "total_weight_g": 2400.0,
                    "total_volume_cm3": 14000.0,
                    "shipping_limit_days": 5.0,
                    "item_count": 2,
                    "unique_sellers": 1,
                    "approved_month": 3,
                },
            },
            {
                "id": "medium_interstate",
                "label": "Menengah: Antar Provinsi (SP → RJ, 21 hari)",
                "payload": {
                    "promised_days": 21.0,
                    "total_price": 140.0,
                    "total_freight_value": 22.0,
                    "seller_state": "SP",
                    "customer_state": "RJ",
                    "primary_category_english": "health_beauty",
                    "primary_payment_type": "credit_card",
                    "total_weight_g": 850.0,
                    "total_volume_cm3": 4500.0,
                    "shipping_limit_days": 6.0,
                    "item_count": 1,
                    "unique_sellers": 1,
                    "approved_month": 5,
                },
            },
            {
                "id": "low_risk_local",
                "label": "Risiko Rendah: Lokal (SP → SP, 18 hari)",
                "payload": {
                    "promised_days": 18.0,
                    "total_price": 95.0,
                    "total_freight_value": 12.5,
                    "seller_state": "SP",
                    "customer_state": "SP",
                    "primary_category_english": "housewares",
                    "primary_payment_type": "boleto",
                    "total_weight_g": 450.0,
                    "total_volume_cm3": 2000.0,
                    "shipping_limit_days": 6.0,
                    "item_count": 1,
                    "unique_sellers": 1,
                    "approved_month": 6,
                },
            },
        ],
    }


@app.post("/api/predict/single")
def api_predict_single(req: SingleOrderRequest) -> dict[str, Any]:
    """Menjalankan prediksi risiko 1 order + Top-5 SHAP lokal."""
    try:
        payload = req.model_dump(exclude={"threshold"}, exclude_none=True)
        return predict_single(payload, threshold=req.threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _format_batch_response(df: pd.DataFrame, threshold: float | None) -> dict[str, Any]:
    """Menjalankan predict_batch dan merangkum metrik ringkasan + baris hasil untuk UI."""
    scored = predict_batch(df, threshold=threshold)
    used_thr = load_artifacts()["default_threshold"] if threshold is None else float(threshold)

    high_count = int((scored["risk_tier"] == "High Risk").sum())
    med_count = int((scored["risk_tier"] == "Medium Risk").sum())
    low_count = int((scored["risk_tier"] == "Low Risk").sum())

    # Pilih kolom penting untuk tabel preview UI dan unduh CSV
    display_cols = [
        c
        for c in [
            "order_id",
            "seller_state",
            "customer_state",
            "promised_days",
            "haversine_distance_km",
            "total_price",
            "total_freight_value",
            "risk_score",
            "risk_pct",
            "risk_tier",
            "predicted_late",
            "recommended_action",
        ]
        if c in scored.columns
    ]
    preview_df = scored[display_cols].sort_values("risk_score", ascending=False)
    # Ganti NaN dengan None agar serialisasi JSON selalu valid
    rows = preview_df.where(preview_df.notna(), None).to_dict(orient="records")

    return {
        "summary": {
            "total_orders": int(len(scored)),
            "threshold_used": round(used_thr, 2),
            "high_risk_count": high_count,
            "medium_risk_count": med_count,
            "low_risk_count": low_count,
            "high_risk_pct": round(high_count / len(scored) * 100, 2),
            "mean_risk_pct": round(float(scored["risk_pct"].mean()), 2),
        },
        "columns": display_cols,
        "rows": rows,
    }


@app.post("/api/predict/batch")
async def api_predict_batch(
    file: UploadFile = File(...),
    threshold: float | None = Form(default=None),
) -> dict[str, Any]:
    """Menerima upload file CSV order T0, memvalidasi skema, dan mengembalikan hasil skor risiko batch."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="File harus berformat .csv.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File CSV yang diunggah kosong.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal membaca CSV: {exc}") from exc

    try:
        return _format_batch_response(df, threshold=threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/predict/sample-batch")
def api_predict_sample_batch(threshold: float | None = None) -> dict[str, Any]:
    """Menjalankan demo cepat Batch CSV pada 200 order Test Set (data/processed/sample_test_orders.csv)."""
    if not SAMPLE_CSV_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample CSV tidak ditemukan di server.")
    df = pd.read_csv(SAMPLE_CSV_PATH)
    return _format_batch_response(df, threshold=threshold)


@app.get("/api/simulator")
def get_simulator_data() -> dict[str, Any]:
    """Mengembalikan data probabilitas Test Set untuk Halaman 2 (Operational Threshold Simulator)."""
    return _load_simulator_payload()


@app.get("/api/diagnostics")
def get_diagnostics() -> dict[str, Any]:
    """Mengembalikan seluruh artefak audit & evaluasi untuk Halaman 3 (Model Diagnostics & Leakage Audit)."""
    schema_audit = _load_json_artifact("step1_schema_audit.json")
    return {
        "metrics": _load_json_artifact("metrics.json"),
        "shap_global": _load_json_artifact("shap_global_importance.json"),
        "leakage_audit": _load_json_artifact("leakage_audit.json"),
        "step2_summary": _load_json_artifact("step2_feature_summary.json"),
        "population_audit": schema_audit.get("population_audit", {}),
    }


# Jika build produksi React (frontend/dist) sudah ada, sajikan langsung oleh FastAPI (1 URL saja untuk deploy)
if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")
