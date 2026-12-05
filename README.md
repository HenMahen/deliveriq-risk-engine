# DeliverIQ: Olist Delivery Risk Engine

DeliverIQ is a pre-dispatch delivery delay risk prediction engine built on the Olist Brazilian E-Commerce dataset (`96,456` completed orders). It extends an earlier descriptive BI dashboard (Phase 1) into a predictive machine learning service (Phase 2) with strict prediction cutoff enforcement (`T0 = order_approved_at`), chronological validation, SHAP explainability, and an interactive operations console.

## Architecture Overview

1. **Data & Leakage Audit (`src/audit_data.py`):** Profiles all core tables, quantifies class imbalance (`8.11%` late deliveries), detects monthly temporal drift, and blacklists post-T0 columns (`order_delivered_carrier_date`, `order_delivered_customer_date`, `order_status`, and `order_reviews.csv`).
2. **Feature Engineering & Temporal Split (`src/features.py`):** Aggregates item, product, and payment tables to order granularity (`1 row = 1 order_id`), cleans non-Brazil GPS outliers (`29` rows) before computing Haversine distance, splits data chronologically (`70%` Train / `15%` Validation / `15%` Test), and computes leakage-free historical seller and route late rates using strictly past expanding windows inside Train plus Bayesian smoothing.
3. **Model Benchmark, Calibration & SHAP (`src/train.py`):** Fits preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) inside `sklearn.pipeline.Pipeline` strictly on Train, benchmarks `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, and `LGBMClassifier`, selects the winner on Validation PR-AUC, and exports global SHAP drivers and diagnostic charts.
4. **Inference & Testing (`src/predict.py`, `tests/`):** Provides decoupled single-order and batch-CSV prediction functions with local SHAP attributions, schema validation, and `13` automated tests (`pytest`).
5. **Web Application (`api/main.py`, `frontend/`):** Serves a FastAPI REST API alongside a React, TypeScript, Tailwind CSS, and Recharts operations console in Indonesian across three views: Risk Prediction & Local SHAP, Operational Threshold Simulator, and Model Diagnostics & Leakage Audit.

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `src/audit_data.py` | Step 1 schema, population, drift, and T0 leakage audit |
| `src/features.py` | Step 2 order-level aggregation, Haversine distance, and temporal split |
| `src/train.py` | Step 3 preprocessing pipeline, 4-model benchmark, calibration, and SHAP |
| `src/predict.py` | Step 4 inference module (`predict_single`, `predict_batch`) and local SHAP |
| `api/main.py` | Step 5 FastAPI REST backend and static frontend serving |
| `frontend/` | Step 5 React + TypeScript + Tailwind + Recharts web console |
| `notebooks/01_eda_leakage_audit.ipynb` | Exploratory analysis and leakage verification notebook |
| `artifacts/` | Saved model (`deliveriq_model.joblib`), metrics, lookup tables, and plots |
| `data/processed/sample_test_orders.csv` | Lightweight 200-order sample from Test Set for batch CSV testing |
| `tests/` | Unit and API integration tests (`test_pipeline.py`, `test_api.py`) |
| `Dockerfile` | Multi-stage Docker build (React frontend + FastAPI Python server) |

## Dataset & Modeling Findings

### Population & Data Quality
* **Raw orders:** `99,441` total rows; `96,456` (`97.0%`) delivered orders with complete timestamps retained (`2,985` / `3.0%` dropped; selection bias documented in `artifacts/leakage_audit.json`).
* **Class balance:** `7,826` late (`8.11%`) vs `88,630` on-time (`91.89%`). Accuracy alone is uninformative (`91.89%` trivial baseline), so models are evaluated using **PR-AUC**, **ROC-AUC**, **Brier Score**, **Recall**, **Precision**, and **F1**.
* **Chronological Temporal Split (`order_approved_at`):**
  * **Train (`70%`):** `67,519` rows | `9.02%` late | `2016-09-15` to `2018-04-16`
  * **Validation (`15%`):** `14,468` rows | `5.38%` late | `2018-04-16` to `2018-06-21` (`9.65%` unseen sellers)
  * **Test (`15%`):** `14,469` rows | `6.60%` late | `2018-06-21` to `2018-08-29` (`25.14%` unseen sellers)

### 4-Model Benchmark Results

| Model | Val PR-AUC | Val ROC-AUC | Val Brier | Test PR-AUC | Test ROC-AUC | Test Brier | Test F1 (Thr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier (prior)` | `0.0538` | `0.5000` | `0.0522` | `0.0660` | `0.5000` | `0.0622` | `0.0000` (`0.50`) |
| `LogisticRegression (balanced)` | `0.1439` | `0.7393` | `0.3064` | `0.0993` | `0.6204` | `0.3915` | `0.1148` (`0.80`) |
| `RandomForest (balanced)` | `0.1265` | `0.7158` | `0.1901` | `0.0635` | `0.4720` | `0.2163` | `0.0952` (`0.60`) |
| **`LGBMClassifier (native log-loss)`** | **`0.1877`** | **`0.7769`** | **`0.0478`** | **`0.1006`** | **`0.6193`** | **`0.0690`** | **`0.1284`** (`0.15`) |

* **Why LightGBM won:** `3.49x` PR-AUC lift over Dummy on Validation (`0.1877` vs `0.0538`) and substantially better probability calibration (`Brier 0.0478` Val / `0.0690` Test) than `class_weight="balanced"` baselines, enabling reliable operational threshold tuning.
* **Top 5 Global SHAP Drivers:** `promised_days` (`0.7079`), `approved_month` (`0.4432`), `route_hist_late_rate` (`0.3473`), `seller_hist_late_rate` (`0.2350`), and `haversine_distance_km` (`0.1755`).
* **Temporal Drift Diagnosis:** Monthly Test evaluation shows strong discrimination in `2018-06` (`ROC-AUC 0.7302`, `PR-AUC 0.0882`) and `2018-07` (`ROC-AUC 0.6778`, `PR-AUC 0.1498`), followed by a sudden regime shift in `2018-08` (`10.58%` late rate, `ROC-AUC 0.5287`), demonstrating why production logistics models require continuous drift monitoring and periodic retraining.

## Local Setup & Running the App

### Prerequisites
* Python 3.11+
* Node.js 20+ and npm (required only for building `frontend/`)

### 1. Run the Web Console Locally (Single Server)
From the repository root (`deliveriq-risk-engine/`):

```powershell
# 1. Create virtual environment and install Python dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Build the React frontend into frontend/dist
cd frontend
npm install
npm run build
cd ..

# 3. Start FastAPI (serves both API and React UI at http://127.0.0.1:8000)
.\.venv\Scripts\uvicorn.exe api.main:app --port 8000
```

Open in your browser:
* **Web Application:** `http://127.0.0.1:8000`
* **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`

For frontend development with hot reload, run `.\.venv\Scripts\uvicorn.exe api.main:app --reload --port 8000` in one terminal and `cd frontend; npm run dev` in a second terminal (`http://localhost:5173`).

### 2. Re-run the Full ML Pipeline from Raw CSVs (Optional)
Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/`, then run:

```powershell
.\.venv\Scripts\python.exe src\audit_data.py
.\.venv\Scripts\python.exe src\features.py
.\.venv\Scripts\python.exe src\train.py
```

## How to Use & Test

### Using the Web Interface
1. **Tab `Prediksi & Alasan` (`Cek 1 Order`):** Choose one of the three preset scenarios or customize origin/destination states, promised SLA, freight cost, weight, category, and approval month, then click **Hitung Risiko Keterlambatan**. The right panel displays delay probability, risk tier, actionable dispatch advice, and the Top 5 local SHAP drivers.
2. **Tab `Prediksi & Alasan` (`Cek Banyak Order (CSV)`):** Click **Coba 200 Data Contoh** to score `data/processed/sample_test_orders.csv` immediately, or upload any CSV containing at least the five required columns (`promised_days`, `total_price`, `total_freight_value`, `seller_state`, `customer_state`). Filter by risk tier and download the scored output via **Unduh Hasil CSV**.
3. **Tab `Simulator Batas Risiko`:** Drag the **Batas Kewaspadaan** slider (`5%` to `60%`) to simulate operational trade-offs across all `14,469` future Test orders in real time (delays caught vs missed, false alarms, inspection workload percentage, and live Confusion Matrix).
4. **Tab `Evaluasi & Audit Data`:** Inspect the 4-model benchmark table, calibration curve, monthly temporal drift chart, Top 12 global SHAP features, and blacklisted post-T0 columns.

### Running Automated & Manual Tests
1. **Run all unit and FastAPI integration tests (`13` tests):**
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
2. **Verify malformed CSV rejection:** Upload a CSV missing required columns in `Cek Banyak Order (CSV)` and confirm the API returns `HTTP 422` with a clear validation message.
3. **Verify API contract directly:** Open `http://127.0.0.1:8000/docs` and execute `POST /api/predict/single` or `GET /api/health`.

## Deployment Guide

Because inference uses Python (`FastAPI`, `LightGBM`, and `SHAP`), static hosts such as GitHub Pages alone cannot run the backend. This repository includes a multi-stage `Dockerfile` that builds `frontend/dist` and serves both the API and UI from one container.

### Option 1: Hugging Face Spaces (Recommended, Free Docker Hosting)
1. Create a new Space at `https://huggingface.co/new-space` with **SDK: Docker** and template **Blank**.
2. Clone the new Space locally and inspect its initial `README.md` (keep the top YAML metadata block containing `sdk: docker` and `app_port: 7860`).
3. Copy the project files (`Dockerfile`, `.dockerignore`, `requirements.txt`, `src/`, `api/`, `frontend/`, `artifacts/`, and `data/processed/sample_test_orders.csv`) into the Space folder, keeping the Space YAML header at the top of `README.md`, then `git add`, `git commit`, and `git push`.
4. Hugging Face Spaces builds the `Dockerfile` and exposes the live application on port `7860` under a single public URL.

### Option 2: Render.com (Docker Web Service)
1. Create a **New Web Service** on `https://render.com` connected to this GitHub repository.
2. Select **Language: Docker** (Render detects `Dockerfile` automatically and injects `$PORT`).
3. Deploy the service to obtain a single public URL serving both FastAPI and the React console.

### Option 3: Split Deployment (Vercel Frontend + Render/HF Backend)
1. Deploy the backend container using Option 1 or Option 2 and copy its public base URL.
2. Import this repository in Vercel with **Root Directory** set to `frontend`, add environment variable `VITE_API_BASE_URL` pointing to your backend URL, and deploy.

## Limitations & Transferability to Maritime B2B Logistics

* **Dataset Scope:** Olist reflects Brazilian retail e-commerce parcel delivery (`2016` to `2018`), not maritime container shipping, so variables such as vessel schedules, port dwell time, customs clearance, and marine weather are absent.
* **Transferable Methodology:** The engineering pattern applies directly to maritime container logistics: strict prediction cutoff (`T0` at booking confirmation or vessel departure), prevention of post-event leakage, chronological evaluation under operational regime shifts, calibrated probabilities, and threshold tuning aligned with inspection team capacity.
