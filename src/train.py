"""Step 3: Pipeline preprocessing anti-leakage, benchmark 4 model, kalibrasi probabilitas, dan SHAP."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Pastikan modul 'src.*' selalu bisa diimpor saat script dijalankan langsung lewat python src/train.py
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
)

# Gunakan backend non-interaktif agar pembuatan plot PNG tidak butuh jendela GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("artifacts")
PLOTS_DIR = ARTIFACTS_DIR / "plots"
RANDOM_STATE = 42


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Membangun ColumnTransformer yang hanya di-fit pada data Train (mencegah leakage imputasi/scaling)."""
    # Pipeline numerik: isi nilai kosong pakai median Train; tambah StandardScaler khusus model linear
    if scale_numeric:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )

    # Pipeline kategorikal: gabungkan kategori langka (<50 kemunculan di Train) agar dimensi OHE tetap ringkas
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=50,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mencari threshold keputusan terbaik (memaksimalkan F1) pada Validation Set."""
    thresholds = np.linspace(0.05, 0.85, 81)
    best_thresh = 0.50
    best_f1 = -1.0
    for thr in thresholds:
        preds = (y_prob >= thr).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thr)
    return round(best_thresh, 2)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Menghitung seluruh metrik evaluasi utama untuk klasifikasi imbalanced dan kalibrasi probabilitas."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "threshold": round(float(threshold), 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def map_encoded_to_business_feature(encoded_name: str) -> str:
    """Memetakan nama kolom hasil ColumnTransformer kembali ke nama fitur bisnis aslinya."""
    if encoded_name.startswith("num__"):
        return encoded_name.replace("num__", "", 1)
    if encoded_name.startswith("cat__"):
        raw = encoded_name.replace("cat__", "", 1)
        for cat_col in CATEGORICAL_FEATURES:
            if raw.startswith(f"{cat_col}_"):
                return cat_col
        return raw
    return encoded_name


def compute_global_shap(
    best_pipeline: Pipeline,
    X_test: pd.DataFrame,
    sample_size: int = 2000,
) -> dict:
    """Menghitung SHAP TreeExplainer global pada sampel Test Set dan menggabungkannya per fitur bisnis."""
    preprocessor = best_pipeline.named_steps["preprocessor"]
    model = best_pipeline.named_steps["classifier"]

    # Ambil sampel deterministik dari Test Set agar perhitungan SHAP cepat namun representatif
    X_sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=RANDOM_STATE)
    X_transformed = preprocessor.transform(X_sample)
    feature_names = list(preprocessor.get_feature_names_out())

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)

    # Normalisasi bentuk array SHAP lintas versi LightGBM/SHAP (ambil kontribusi kelas positif is_late=1)
    if isinstance(shap_values, list):
        shap_matrix = np.asarray(shap_values[1])
    elif np.ndim(shap_values) == 3:
        shap_matrix = np.asarray(shap_values[:, :, 1])
    else:
        shap_matrix = np.asarray(shap_values)

    # Gabungkan kontribusi SHAP kolom one-hot ke level fitur bisnis induknya (mis. semua seller_state_*)
    grouped_shap: dict[str, np.ndarray] = {}
    for idx, feat_name in enumerate(feature_names):
        biz_name = map_encoded_to_business_feature(feat_name)
        if biz_name not in grouped_shap:
            grouped_shap[biz_name] = np.zeros(shap_matrix.shape[0], dtype=float)
        grouped_shap[biz_name] += shap_matrix[:, idx]

    grouped_importance = [
        {
            "feature": biz_name,
            "mean_abs_shap": round(float(np.mean(np.abs(vals))), 5),
        }
        for biz_name, vals in grouped_shap.items()
    ]
    grouped_importance.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    raw_importance = [
        {
            "encoded_feature": feat_name,
            "mean_abs_shap": round(float(np.mean(np.abs(shap_matrix[:, idx]))), 5),
        }
        for idx, feat_name in enumerate(feature_names)
    ]
    raw_importance.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    return {
        "sample_size": int(len(X_sample)),
        "grouped_feature_importance": grouped_importance,
        "top_encoded_features": raw_importance[:20],
    }


def save_diagnostic_plots(
    y_test: np.ndarray,
    test_probs_by_model: dict[str, np.ndarray],
    best_model_name: str,
    best_threshold: float,
    shap_report: dict,
) -> None:
    """Membuat dan menyimpan 3 grafik diagnostik (PR/ROC, Kalibrasi/Confusion Matrix, Global SHAP)."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Grafik Perbandingan PR Curve & ROC Curve untuk keempat model pada Test Set
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {
        "dummy_prior": "#6b7280",
        "logistic_regression": "#2563eb",
        "random_forest": "#059669",
        "lightgbm": "#dc2626",
    }
    labels_pretty = {
        "dummy_prior": "Dummy Baseline",
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "lightgbm": "LightGBM",
    }

    for name, probs in test_probs_by_model.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax1.plot(rec, prec, label=f"{labels_pretty[name]} (PR-AUC={ap:.3f})", color=colors[name], linewidth=2)

        fpr, tpr, _ = roc_curve(y_test, probs)
        roc = roc_auc_score(y_test, probs)
        ax2.plot(fpr, tpr, label=f"{labels_pretty[name]} (ROC-AUC={roc:.3f})", color=colors[name], linewidth=2)

    ax1.set_title("Precision-Recall Curve (Test Set)")
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.legend(loc="upper right", fontsize=9)

    ax2.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", linewidth=1)
    ax2.set_title("ROC Curve (Test Set)")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "pr_roc_curves.png", dpi=150)
    plt.close(fig)

    # 2. Grafik Calibration Curve & Confusion Matrix untuk model terbaik pada Test Set
    best_probs = test_probs_by_model[best_model_name]
    prob_true, prob_pred = calibration_curve(y_test, best_probs, n_bins=10, strategy="quantile")
    brier = brier_score_loss(y_test, best_probs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", label="Kalibrasi Sempurna")
    ax1.plot(prob_pred, prob_true, marker="o", color="#dc2626", linewidth=2, label=f"{labels_pretty[best_model_name]} (Brier={brier:.4f})")
    ax1.set_title("Calibration Curve (Test Set)")
    ax1.set_xlabel("Rata-rata Probabilitas Prediksi")
    ax1.set_ylabel("Proporsi Keterlambatan Aktual")
    ax1.legend(loc="upper left", fontsize=9)

    y_pred = (best_probs >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_title(f"Confusion Matrix — {labels_pretty[best_model_name]} (thr={best_threshold:.2f})")
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Pred On-Time (0)", "Pred Late (1)"])
    ax2.set_yticklabels(["Actual On-Time (0)", "Actual Late (1)"])
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "white" if val > cm.max() * 0.55 else "#111827"
            ax2.text(j, i, f"{val:,}", ha="center", va="center", color=text_color, fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "calibration_confusion.png", dpi=150)
    plt.close(fig)

    # 3. Grafik Top-15 Global SHAP Feature Importance (dikelompokkan per fitur bisnis)
    top_shap = shap_report["grouped_feature_importance"][:15][::-1]
    feats = [item["feature"] for item in top_shap]
    vals = [item["mean_abs_shap"] for item in top_shap]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(feats, vals, color="#2563eb", alpha=0.88)
    ax.set_title(f"Top 15 Global SHAP Drivers — {labels_pretty[best_model_name]} (Test Sample)")
    ax.set_xlabel("Rata-rata |SHAP value| (dampak pada log-odds keterlambatan)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "shap_global_summary.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Melatih & membandingkan 4 model, memilih pemenang pada Val, lalu menguji sekali pada Test Set."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Muat dataset hasil Temporal Split Step 2
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    X_train, y_train = train_df[ALL_MODEL_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[ALL_MODEL_FEATURES], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[ALL_MODEL_FEATURES], test_df[TARGET_COL].to_numpy()

    # 2. Definisikan 4 kandidat model dari baseline paling sederhana hingga gradient boosting
    model_specs = {
        "dummy_prior": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("classifier", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        C=0.5,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        # LightGBM memakai objective binary log-loss alami tanpa distorsi class_weight
        # agar ranking (PR-AUC) tinggi sekaligus probabilitasnya terkalibrasi baik (Brier rendah)
        "lightgbm": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    LGBMClassifier(
                        n_estimators=350,
                        learning_rate=0.03,
                        num_leaves=31,
                        min_child_samples=50,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=2.0,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }

    trained_models: dict[str, Pipeline] = {}
    val_metrics: dict[str, dict] = {}
    test_metrics: dict[str, dict] = {}
    test_probs_by_model: dict[str, np.ndarray] = {}

    print("=== DELIVERIQ STEP 3: 4-MODEL BENCHMARK & SHAP ===")
    for name, pipe in model_specs.items():
        # Latih setiap pipeline HANYA pada data Train
        pipe.fit(X_train, y_train)
        trained_models[name] = pipe

        # Evaluasi dan tuning threshold HANYA pada data Validation
        val_prob = pipe.predict_proba(X_val)[:, 1]
        tuned_thr = 0.50 if name == "dummy_prior" else find_best_f1_threshold(y_val, val_prob)
        val_eval = evaluate_predictions(y_val, val_prob, threshold=tuned_thr)
        val_metrics[name] = val_eval

        # Simpan evaluasi akhir pada Test Set memakai threshold yang sudah dikunci dari Validation
        test_prob = pipe.predict_proba(X_test)[:, 1]
        test_probs_by_model[name] = test_prob
        test_eval = evaluate_predictions(y_test, test_prob, threshold=tuned_thr)
        test_metrics[name] = test_eval

        print(
            f"  {name:<20} | VAL PR-AUC={val_eval['pr_auc']:.4f}, ROC={val_eval['roc_auc']:.4f}, Brier={val_eval['brier_score']:.4f} "
            f"| TEST PR-AUC={test_eval['pr_auc']:.4f}, ROC={test_eval['roc_auc']:.4f}, F1={test_eval['f1']:.4f} (thr={tuned_thr:.2f})"
        )

    # 3. Pilih model terbaik berdasarkan metrik utama PR-AUC pada Validation Set
    best_model_name = max(val_metrics, key=lambda k: val_metrics[k]["pr_auc"])
    best_pipeline = trained_models[best_model_name]
    best_threshold = val_metrics[best_model_name]["threshold"]

    # 4. Hitung Global SHAP pada sampel Test Set untuk model pemenang
    shap_report = compute_global_shap(best_pipeline, X_test, sample_size=2000)

    # 5. Simpan seluruh artefak model, metrik, prediksi Test untuk simulator, dan plot diagnostik
    model_path = ARTIFACTS_DIR / "deliveriq_model.joblib"
    joblib.dump(best_pipeline, model_path, compress=3)

    # Simpan probabilitas prediksi Test Set ringan untuk Halaman 2 (Operational Threshold Simulator)
    test_pred_df = pd.DataFrame(
        {
            "order_id": test_df["order_id"],
            "order_approved_at": test_df["order_approved_at"],
            "seller_state": test_df["seller_state"],
            "customer_state": test_df["customer_state"],
            "promised_days": test_df["promised_days"].round(2),
            "haversine_distance_km": test_df["haversine_distance_km"].round(1),
            "y_true": y_test,
            "y_prob": np.round(test_probs_by_model[best_model_name], 5),
        }
    )
    test_pred_path = ARTIFACTS_DIR / "test_predictions.csv"
    test_pred_df.to_csv(test_pred_path, index=False)

    # Simpan titik kurva kalibrasi ke metrics.json agar mudah ditampilkan di tab diagnostik
    prob_true_bins, prob_pred_bins = calibration_curve(
        y_test, test_probs_by_model[best_model_name], n_bins=10, strategy="quantile"
    )

    # Hitung stabilitas performa model pemenang per bulan di Test Set (mendeteksi temporal drift)
    test_months = pd.to_datetime(test_df["order_approved_at"]).dt.to_period("M").astype(str)
    monthly_test_stability = []
    best_test_probs = test_probs_by_model[best_model_name]
    for month_str in sorted(test_months.unique()):
        mask = (test_months == month_str).to_numpy()
        y_m = y_test[mask]
        p_m = best_test_probs[mask]
        monthly_test_stability.append(
            {
                "month": month_str,
                "orders": int(mask.sum()),
                "late_rate_pct": round(float(y_m.mean() * 100), 2),
                "pr_auc": round(float(average_precision_score(y_m, p_m)), 4),
                "roc_auc": round(float(roc_auc_score(y_m, p_m)), 4),
                "brier_score": round(float(brier_score_loss(y_m, p_m)), 4),
            }
        )

    metrics_payload = {
        "selection_metric": "val.pr_auc",
        "selected_model": best_model_name,
        "recommended_threshold": best_threshold,
        "dataset_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "class_balance_pct": {
            "train": round(float(y_train.mean() * 100), 2),
            "val": round(float(y_val.mean() * 100), 2),
            "test": round(float(y_test.mean() * 100), 2),
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "monthly_test_stability": monthly_test_stability,
        "calibration_bins_test": {
            "mean_predicted_prob": [round(float(x), 4) for x in prob_pred_bins],
            "fraction_of_positives": [round(float(x), 4) for x in prob_true_bins],
        },
    }
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    shap_path = ARTIFACTS_DIR / "shap_global_importance.json"
    shap_path.write_text(json.dumps(shap_report, indent=2), encoding="utf-8")

    save_diagnostic_plots(
        y_test=y_test,
        test_probs_by_model=test_probs_by_model,
        best_model_name=best_model_name,
        best_threshold=best_threshold,
        shap_report=shap_report,
    )

    print(f"\nSelected best model (by Val PR-AUC): {best_model_name} (recommended threshold={best_threshold:.2f})")
    print("Top 5 Global SHAP business drivers :")
    for item in shap_report["grouped_feature_importance"][:5]:
        print(f"  - {item['feature']:<25}: {item['mean_abs_shap']:.5f}")
    print(f"Saved model artifact : {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    print(f"Saved metrics & SHAP : {metrics_path}, {shap_path}")
    print(f"Saved test simulator : {test_pred_path} ({test_pred_path.stat().st_size / 1024:.1f} KB)")
    print(f"Saved plots          : {PLOTS_DIR}")


if __name__ == "__main__":
    main()
