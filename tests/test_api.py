"""Step 5: Unit & integration test untuk seluruh endpoint REST API FastAPI (api/index.py)."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.index import app

client = TestClient(app)
SAMPLE_CSV_PATH = ROOT_DIR / "data" / "processed" / "sample_test_orders.csv"


def test_health_and_metadata_endpoints() -> None:
    """Endpoint /api/health dan /api/metadata harus mengembalikan status ok dan daftar preset."""
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    meta = client.get("/api/metadata")
    assert meta.status_code == 200
    body = meta.json()
    assert len(body["states"]) >= 20
    assert len(body["presets"]) >= 3


def test_single_prediction_endpoint() -> None:
    """Endpoint POST /api/predict/single harus mengembalikan skor risiko valid + 5 driver SHAP."""
    res = client.post(
        "/api/predict/single",
        json={
            "promised_days": 14,
            "total_price": 180,
            "total_freight_value": 42,
            "seller_state": "SP",
            "customer_state": "BA",
            "approved_month": 3,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["risk_score"] <= 1.0
    assert len(data["top_shap_drivers"]) == 5


def test_batch_csv_upload_and_error_handling() -> None:
    """Upload CSV valid harus sukses (200), sedangkan CSV salah skema harus mengembalikan HTTP 422."""
    with SAMPLE_CSV_PATH.open("rb") as f:
        ok_res = client.post(
            "/api/predict/batch",
            files={"file": ("sample_test_orders.csv", f, "text/csv")},
            data={"threshold": "0.15"},
        )
    assert ok_res.status_code == 200
    ok_body = ok_res.json()
    assert ok_body["summary"]["total_orders"] == 200
    assert len(ok_body["rows"]) == 200

    # Uji skenario negatif: CSV dengan kolom salah harus ditolak rapi (HTTP 422)
    bad_res = client.post(
        "/api/predict/batch",
        files={"file": ("broken.csv", b"col_a,col_b\n1,2\n", "text/csv")},
    )
    assert bad_res.status_code == 422


def test_simulator_and_diagnostics_endpoints() -> None:
    """Endpoint simulator dan diagnostik harus menyediakan data Test Set, benchmark 4 model, dan leakage audit."""
    sim = client.get("/api/simulator")
    assert sim.status_code == 200
    sim_body = sim.json()
    assert sim_body["total_orders"] == len(sim_body["y_true"]) == len(sim_body["y_prob"]) == 14469

    diag = client.get("/api/diagnostics")
    assert diag.status_code == 200
    diag_body = diag.json()
    assert diag_body["metrics"]["selected_model"] == "hist_gbdt"
    assert len(diag_body["leakage_audit"]["blacklisted_post_t0_columns"]) >= 5
