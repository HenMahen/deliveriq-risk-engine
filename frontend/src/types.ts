/** Tipe data TypeScript yang sinkron dengan kontrak JSON backend FastAPI (api/main.py). */

export interface PresetOrder {
  id: string;
  label: string;
  payload: SingleOrderPayload;
}

export interface MetadataResponse {
  states: string[];
  top_categories: string[];
  payment_types: string[];
  global_late_rate: number;
  default_threshold: number;
  presets: PresetOrder[];
}

export interface SingleOrderPayload {
  promised_days: number;
  total_price: number;
  total_freight_value: number;
  seller_state: string;
  customer_state: string;
  primary_category_english: string;
  primary_payment_type: string;
  total_weight_g: number;
  total_volume_cm3: number;
  shipping_limit_days: number;
  item_count: number;
  unique_sellers: number;
  approved_month: number;
  threshold?: number;
}

export interface ShapDriver {
  feature: string;
  feature_value: string | number | null;
  shap_value: number;
  direction: 'Menaikkan Risiko' | 'Menurunkan Risiko';
}

export interface SinglePredictionResponse {
  risk_score: number;
  risk_pct: number;
  threshold_used: number;
  predicted_late: number;
  risk_tier: 'Low Risk' | 'Medium Risk' | 'High Risk';
  recommended_action: string;
  shap_base_value: number;
  top_shap_drivers: ShapDriver[];
  derived_features: {
    haversine_distance_km: number | null;
    freight_ratio: number;
    is_cross_state: number;
    route_hist_late_rate: number;
    seller_hist_late_rate: number;
  };
}

export interface BatchRow {
  order_id?: string;
  seller_state?: string;
  customer_state?: string;
  promised_days?: number | null;
  haversine_distance_km?: number | null;
  total_price?: number | null;
  total_freight_value?: number | null;
  risk_score: number;
  risk_pct: number;
  risk_tier: 'Low Risk' | 'Medium Risk' | 'High Risk';
  predicted_late: number;
  recommended_action: string;
}

export interface BatchPredictionResponse {
  summary: {
    total_orders: number;
    threshold_used: number;
    high_risk_count: number;
    medium_risk_count: number;
    low_risk_count: number;
    high_risk_pct: number;
    mean_risk_pct: number;
  };
  columns: string[];
  rows: BatchRow[];
}

export interface SimulatorOrderRow {
  order_id: string;
  order_approved_at: string;
  seller_state: string;
  customer_state: string;
  promised_days: number;
  haversine_distance_km: number;
  y_true: number;
  y_prob: number;
}

export interface SimulatorResponse {
  total_orders: number;
  total_actual_late: number;
  base_late_rate_pct: number;
  recommended_threshold: number;
  y_true: number[];
  y_prob: number[];
  top_orders: SimulatorOrderRow[];
}

export interface ModelMetricEntry {
  pr_auc: number;
  roc_auc: number;
  brier_score: number;
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
}

export interface DiagnosticsResponse {
  metrics: {
    selection_metric: string;
    selected_model: string;
    recommended_threshold: number;
    dataset_sizes: { train: number; val: number; test: number };
    class_balance_pct: { train: number; val: number; test: number };
    validation_metrics: Record<string, ModelMetricEntry>;
    test_metrics: Record<string, ModelMetricEntry>;
    monthly_test_stability: Array<{
      month: string;
      orders: number;
      late_rate_pct: number;
      pr_auc: number;
      roc_auc: number;
      brier_score: number;
    }>;
    calibration_bins_test: {
      mean_predicted_prob: number[];
      fraction_of_positives: number[];
    };
  };
  shap_global: {
    sample_size: number;
    grouped_feature_importance: Array<{ feature: string; mean_abs_shap: number }>;
  };
  leakage_audit: {
    prediction_cutoff_t0: { column: string; rationale: string };
    target_definition: { column: string; rule: string; selection_bias_note: string };
    blacklisted_post_t0_columns: Array<{
      table: string;
      column: string;
      reason: string;
      severity: string;
    }>;
    validation_guardrails: string[];
  };
  step2_summary: {
    total_orders_processed: number;
    feature_count: { total: number; numeric: number; categorical: number };
    geo_outliers_removed_outside_brazil: number;
    cold_start_stats: {
      val_unseen_sellers_pct: number;
      test_unseen_sellers_pct: number;
    };
  };
}
