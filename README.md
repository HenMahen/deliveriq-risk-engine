# DeliverIQ — Olist Delivery Risk Engine

> **Phase 2 (Predictive ML & Explainability):** Extension of the descriptive *Olist E-Commerce Sales Analytics Dashboard* (Phase 1) into an end-to-end delivery delay risk prediction engine with strict $T_0$ anti-leakage controls, chronological validation, SHAP explainability, and operational threshold simulation.

## Project Objective

Predict whether a newly approved e-commerce shipment will arrive **after** its promised delivery date (`is_late = 1`) at the exact operational cutoff **$T_0$ (`order_approved_at`)** — enabling operations teams to prioritize manual intervention before dispatch.

## Repository Structure

```text
deliveriq-risk-engine/
├── data/
│   ├── raw/                 # Raw Olist Kaggle CSVs (gitignored)
│   └── processed/           # Feature tables & lightweight test sample for app
├── notebooks/
│   └── 01_eda_leakage_audit.ipynb
├── src/
│   ├── __init__.py
│   ├── audit_data.py        # Step 1: Schema, population, drift, and T0 leakage audit
│   ├── features.py          # Step 2: Order-level aggregation, Haversine, temporal split
│   ├── train.py             # Step 3: Preprocessing, 4-model benchmark, calibration, SHAP
│   └── predict.py           # Step 4: Inference module + local SHAP attributions
├── api/
│   └── main.py              # Step 5: FastAPI REST inference, simulator & diagnostics API
├── frontend/                # Step 5: React + TypeScript + Tailwind + Recharts Console
├── artifacts/               # Audit JSONs, trained model (.joblib), metrics & plots
├── tests/
│   ├── test_pipeline.py     # Step 4: Unit tests for ML pipeline & anti-leakage
│   └── test_api.py          # Step 5: Integration tests for FastAPI endpoints
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start (Local Setup)

1. **Create virtual environment & install dependencies (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Place raw Olist CSV files in `data/raw/`:**
   Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place the CSV files inside `data/raw/` (`orders.csv`, `order_items.csv`, `order_payments.csv`, `order_reviews.csv`, `products.csv`, `sellers.csv`, `customers.csv`, `geolocation.csv`, `category_translation.csv`).
3. **Run Step 1 Data & Leakage Audit:**
   ```powershell
   python src/audit_data.py
   ```
4. **Run Step 2 Feature Engineering & Temporal Split:**
   ```powershell
   python src/features.py
   ```
5. **Run Step 3 Model Benchmark, Calibration & SHAP:**
   ```powershell
   python src/train.py
   ```
6. **Run Step 4 & 5 Unit / API Tests:**
   ```powershell
   pytest -v
   ```
7. **Run Web App Locally (FastAPI + React/TypeScript):**
   ```powershell
   # Build production React console once (served directly by FastAPI on http://127.0.0.1:8000)
   cd frontend
   npm install
   npm run build
   cd ..
   uvicorn api.main:app --reload --port 8000
   ```
   *(For frontend hot-reload dev mode, run `uvicorn api.main:app --reload --port 8000` in terminal 1 and `npm run dev` inside `frontend/` in terminal 2 — Vite proxies `/api` automatically.)*

## Step 1 Key Audit Findings

Generated automatically by `src/audit_data.py` into `artifacts/step1_schema_audit.json` and `artifacts/leakage_audit.json`:

| Metric | Value | Engineering Implication |
| :--- | :--- | :--- |
| Total raw orders | `99,441` | Full Olist orders table |
| Valid modeling population | `96,456` (`97.0%`) | `delivered` orders with non-null `order_approved_at`, actual delivery, and estimated delivery (`2,985` / `3.0%` dropped — selection bias documented) |
| Class balance (`is_late = 1`) | `7,826` (`8.11%`) | **Imbalanced target** — Accuracy alone is misleading (`91.89%` trivial baseline); prioritize **PR-AUC, ROC-AUC, Recall, Precision, F1, and threshold tuning** |
| Approved timestamp range ($T_0$) | `2016-09-15` to `2018-08-29` | Strong monthly late-rate drift (`3.1%–5.6%` typical vs `14.11%` in Nov 2017 and `21.60%` in Mar 2018) $\rightarrow$ requires **chronological Temporal Split** |
| Multi-item / Multi-seller orders | `9,803` (max `21` items) / `1,278` | Must aggregate `order_items.csv` to `order_id` grain before merging to prevent 1-to-many row duplication |
| Timestamp sanity check | `6` orders with `promised_days <= 0` | Median `promised_days` = `22.67` days; `0` orders with negative approval delay (median `0.34` hours) |

### Strict $T_0$ Anti-Leakage Policy (`order_approved_at`)

All post-$T_0$ columns are explicitly blacklisted in `artifacts/leakage_audit.json`:
- `orders.csv`: `order_delivered_carrier_date`, `order_delivered_customer_date`, `order_status`
- `order_reviews.csv`: all columns (`review_score`, comments, timestamps — post-delivery reverse causality)
- `closed_deals.csv` & `mql.csv`: out-of-scope B2B marketing funnel tables

## Step 2 Feature Engineering & Temporal Split Summary

Generated by `src/features.py` into `data/processed/` (`train.csv`, `val.csv`, `test.csv`, `sample_test_orders.csv`) and `artifacts/` (`feature_lookup.json`, `step2_feature_summary.json`):

- **Granularity:** `96,456` unique orders (`1 row = 1 order_id`, verified via assertions after aggregating `order_items`, `products`, and `order_payments`).
- **Features (`30` total, strictly at $T_0$):** `26` numeric (`promised_days`, `shipping_limit_days`, `haversine_distance_km`, `freight_ratio`, weights/volume, calendar features, and leakage-free historical seller/route rates) + `4` categorical (`seller_state`, `customer_state`, `primary_category_english`, `primary_payment_type`).
- **Data Cleaning Highlights:** Filtered `29` non-Brazil GPS outliers before median zip centroid computation; flagged `is_geo_missing` (`477` orders) and `is_promised_anomaly` (`6` orders); kept numeric missing values (`haversine_distance_km`, `weight/volume`, `1` missing payment) unimputed so Step 3 fits median imputation strictly on Train.
- **Chronological Temporal Split (zero overlap):**
  - **Train (`70%`):** `67,519` rows | `9.02%` late | `2016-09-15` to `2018-04-16`
  - **Validation (`15%`):** `14,468` rows | `5.38%` late | `2018-04-16` to `2018-06-21` (`9.65%` cold-start unseen sellers)
  - **Test (`15%`):** `14,469` rows | `6.60%` late | `2018-06-21` to `2018-08-29` (`25.14%` cold-start unseen sellers)
- **Zero-Leakage Historical Rates:** Computed via strictly-past expanding windows inside Train (`seller_smoothing_m=10`, `route_smoothing_m=20`) and frozen Train lookup with global prior fallback for Validation/Test.

## Step 3 Model Benchmark, Calibration & SHAP Summary

Generated by `src/train.py` (all preprocessing fitted strictly inside `Pipeline` on Train; model and threshold selected strictly on Validation; evaluated once on future Test Set):

| Model | Val PR-AUC | Val ROC-AUC | Val Brier | Test PR-AUC | Test ROC-AUC | Test Brier | Test F1 (Val-Tuned Thr) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier (prior)` | `0.0538` | `0.5000` | `0.0522` | `0.0660` | `0.5000` | `0.0622` | `0.0000` (`0.50`) |
| `LogisticRegression (balanced)` | `0.1439` | `0.7393` | `0.3064` | `0.0993` | `0.6204` | `0.3915` | `0.1148` (`0.80`) |
| `RandomForest (balanced)` | `0.1265` | `0.7158` | `0.1901` | `0.0635` | `0.4720` | `0.2163` | `0.0952` (`0.60`) |
| **`LightGBM (native log-loss)`** | **`0.1877`** | **`0.7769`** | **`0.0478`** | **`0.1006`** | **`0.6193`** | **`0.0690`** | **`0.1284`** (`0.15`) |

- **Selected Model:** `LightGBM` (`artifacts/deliveriq_model.joblib`, `520 KB`), achieving **3.49× PR-AUC lift** over Dummy on Validation (`0.1877` vs `0.0538`) and substantially better probability calibration (`Brier 0.0478` Val / `0.0690` Test) than `class_weight="balanced"` baselines.
- **Top 5 Global SHAP Business Drivers:** `promised_days` (`0.708`), `approved_month` (`0.443`), `route_hist_late_rate` (`0.347`), `seller_hist_late_rate` (`0.235`), `haversine_distance_km` (`0.175`).
- **Temporal Drift Finding (Honest Error Analysis):** Breaking down Test performance by month shows strong generalization in `2018-06` (`ROC-AUC 0.7302`, `PR-AUC 0.0882`) and `2018-07` (`ROC-AUC 0.6778`, `PR-AUC 0.1498`), followed by an exogenous regime shift in `2018-08` (when late rate jumped from `1.36%` in June to `10.58%`, pushing August discrimination to `0.5287`). This empirically motivates continuous drift monitoring and periodic retraining in production logistics systems.

## Project Roadmap

- [x] **Step 0:** Project structure, `.gitignore`, `.venv`, `requirements.txt`, GitHub repo setup
- [x] **Step 1:** Schema audit, population & imbalance check, monthly drift check, $T_0$ leakage audit (`src/audit_data.py`, `artifacts/step1_schema_audit.json`, `artifacts/leakage_audit.json`, `notebooks/01_eda_leakage_audit.ipynb`)
- [x] **Step 2:** Multi-table order-level feature engineering, Haversine distance, chronological Temporal Split (`src/features.py`, `artifacts/feature_lookup.json`, `artifacts/step2_feature_summary.json`, `data/processed/sample_test_orders.csv`)
- [x] **Step 3:** Preprocessing pipeline, 4-model benchmark (`Dummy`, `LogisticRegression`, `RandomForest`, `LightGBM`), calibration & SHAP (`src/train.py`, `artifacts/deliveriq_model.joblib`, `artifacts/metrics.json`, `artifacts/shap_global_importance.json`, `artifacts/plots/`)
- [x] **Step 4:** Decoupled inference module (`src/predict.py` — `predict_single`, `predict_batch`, local SHAP explanations) + `9` passing unit tests (`tests/test_pipeline.py`)
- [x] **Step 5:** Production-style **FastAPI REST API** (`api/main.py`) + custom **React/TypeScript/Tailwind/Recharts Operations Console** (`frontend/`, 3 AI-focused views: Risk Prediction & SHAP, Operational Threshold Simulator, Diagnostics & Leakage Audit) + `4` API integration tests (`tests/test_api.py`)
- [ ] **Step 6:** Cloud deployment, portfolio slides & B2B maritime logistics transferability notes
