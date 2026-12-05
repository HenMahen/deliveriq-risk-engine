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
├── app/
│   └── streamlit_app.py     # Step 5: 3-page AI decision-support app
├── artifacts/               # Audit JSONs, trained model (.joblib), metrics & plots
├── tests/
│   └── test_pipeline.py     # Step 4: Unit tests for schema validation & predictions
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

## Project Roadmap

- [x] **Step 0:** Project structure, `.gitignore`, `.venv`, `requirements.txt`, GitHub repo setup
- [x] **Step 1:** Schema audit, population & imbalance check, monthly drift check, $T_0$ leakage audit (`src/audit_data.py`, `artifacts/step1_schema_audit.json`, `artifacts/leakage_audit.json`, `notebooks/01_eda_leakage_audit.ipynb`)
- [ ] **Step 2:** Multi-table order-level feature engineering, Haversine distance, chronological Temporal Split (`src/features.py`)
- [ ] **Step 3:** Preprocessing pipeline, 4-model benchmark (`Dummy`, `LogisticRegression`, `RandomForest`, `LightGBM`/`XGBoost`), calibration & SHAP (`src/train.py`)
- [ ] **Step 4:** Inference module (`src/predict.py`) + unit tests (`tests/test_pipeline.py`)
- [ ] **Step 5:** 3-page Streamlit AI Risk Decision-Support App (`app/streamlit_app.py`)
- [ ] **Step 6:** End-to-end QA, Streamlit Community Cloud deployment, portfolio slides & B2B maritime logistics transferability notes
