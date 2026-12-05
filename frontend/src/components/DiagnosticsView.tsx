import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ShieldAlert, ShieldCheck } from 'lucide-react';
import type { DiagnosticsResponse } from '../types';

interface DiagnosticsViewProps {
  data: DiagnosticsResponse;
}

const MODEL_LABELS: Record<string, string> = {
  dummy_prior: 'Dummy Baseline (Prior)',
  logistic_regression: 'Logistic Regression (Balanced)',
  random_forest: 'Random Forest (Balanced)',
  lightgbm: 'LightGBM (Native Log-Loss)',
};

export default function DiagnosticsView({ data }: DiagnosticsViewProps) {
  const { metrics, shap_global, leakage_audit, step2_summary } = data;
  const modelOrder = ['dummy_prior', 'logistic_regression', 'random_forest', 'lightgbm'];

  const calibrationChartData = metrics.calibration_bins_test.mean_predicted_prob.map((pred, idx) => ({
    predicted: Number((pred * 100).toFixed(2)),
    actual: Number((metrics.calibration_bins_test.fraction_of_positives[idx] * 100).toFixed(2)),
    perfect: Number((pred * 100).toFixed(2)),
  }));

  const shapTop12 = shap_global.grouped_feature_importance.slice(0, 12).reverse();

  return (
    <div className="space-y-6">
      <div className="border-b border-[#D8D3C6] pb-4">
        <p className="font-mono-num text-xs uppercase tracking-wider text-[#4C5D6F]">
          Chronological Temporal Split · {metrics.dataset_sizes.train.toLocaleString()} Train / {metrics.dataset_sizes.val.toLocaleString()} Val / {metrics.dataset_sizes.test.toLocaleString()} Test
        </p>
        <h1 className="font-display mt-1 text-2xl font-bold tracking-tight text-[#0E2439]">
          Model Benchmark, Temporal Drift & T0 Leakage Audit
        </h1>
      </div>

      {/* Tabel perbandingan 4 model */}
      <section className="rounded border border-[#D8D3C6] bg-white">
        <div className="border-b border-[#D8D3C6] px-5 py-3.5">
          <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
            4-Model Chronological Benchmark (Selection Metric: Validation PR-AUC)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            All imputers, encoders, and scalers fit strictly on Train. Thresholds tuned on Validation and evaluated once on Test.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="bg-[#F4F2EC] text-[11px] uppercase tracking-wider text-[#4C5D6F]">
              <tr>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Model</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Val PR-AUC</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Val ROC-AUC</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Val Brier</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Test PR-AUC</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Test ROC-AUC</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Test Brier</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Test F1 (Thr)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EAE6DC]">
              {modelOrder.map((key) => {
                const v = metrics.validation_metrics[key];
                const t = metrics.test_metrics[key];
                const isWinner = key === metrics.selected_model;
                return (
                  <tr
                    key={key}
                    className={isWinner ? 'bg-[#F8FAF9] font-semibold' : 'hover:bg-[#FAF9F5]'}
                  >
                    <td
                      className={`px-4 py-2.5 text-[#0E2439] ${
                        isWinner ? 'border-l-4 border-[#0D6E6E]' : ''
                      }`}
                    >
                      {MODEL_LABELS[key] ?? key}
                      {isWinner && (
                        <span className="ml-2 rounded-sm bg-[#0D6E6E] px-1.5 py-0.5 font-mono-num text-[10px] text-white">
                          SELECTED
                        </span>
                      )}
                    </td>
                    <td className="font-mono-num px-3 py-2.5 text-right">{v.pr_auc.toFixed(4)}</td>
                    <td className="font-mono-num px-3 py-2.5 text-right">{v.roc_auc.toFixed(4)}</td>
                    <td className="font-mono-num px-3 py-2.5 text-right">{v.brier_score.toFixed(4)}</td>
                    <td className="font-mono-num px-3 py-2.5 text-right">{t.pr_auc.toFixed(4)}</td>
                    <td className="font-mono-num px-3 py-2.5 text-right">{t.roc_auc.toFixed(4)}</td>
                    <td className="font-mono-num px-3 py-2.5 text-right">{t.brier_score.toFixed(4)}</td>
                    <td className="font-mono-num px-3 py-2.5 text-right">
                      {t.f1.toFixed(4)} ({t.threshold.toFixed(2)})
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Baris grafik Kalibrasi + Monthly Temporal Drift */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded border border-[#D8D3C6] bg-white p-5">
          <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
            Probability Calibration Curve (Test Set)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Native log-loss LightGBM achieves Brier{' '}
            <strong className="font-mono-num text-[#0E2439]">
              {metrics.test_metrics.lightgbm.brier_score.toFixed(4)}
            </strong>{' '}
            vs. balanced Logistic Regression ({metrics.test_metrics.logistic_regression.brier_score.toFixed(4)}).
          </p>
          <div className="mt-4 h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calibrationChartData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EAE6DC" />
                <XAxis
                  dataKey="predicted"
                  unit="%"
                  tick={{ fontSize: 11, fill: '#4C5D6F', fontFamily: 'JetBrains Mono' }}
                />
                <YAxis
                  unit="%"
                  tick={{ fontSize: 11, fill: '#4C5D6F', fontFamily: 'JetBrains Mono' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    border: '1px solid #D8D3C6',
                    fontSize: '12px',
                    fontFamily: 'JetBrains Mono',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line
                  type="monotone"
                  dataKey="perfect"
                  name="Perfect Calibration"
                  stroke="#94A3B8"
                  strokeDasharray="4 4"
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="actual"
                  name="Observed Late Rate (%)"
                  stroke="#C84B24"
                  strokeWidth={2.2}
                  dot={{ r: 3.5 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded border border-[#D8D3C6] bg-white p-5">
          <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
            Monthly Temporal Drift Diagnosis (Test Set)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Strong ranking in Jun–Jul (ROC 0.73 → 0.68) followed by an August 2018 regime shift (late rate 10.58%).
          </p>
          <div className="mt-4 h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={metrics.monthly_test_stability} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EAE6DC" />
                <XAxis
                  dataKey="month"
                  tick={{ fontSize: 11, fill: '#4C5D6F', fontFamily: 'JetBrains Mono' }}
                />
                <YAxis
                  yAxisId="left"
                  unit="%"
                  tick={{ fontSize: 11, fill: '#4C5D6F', fontFamily: 'JetBrains Mono' }}
                />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  domain={[0.4, 0.85]}
                  tick={{ fontSize: 11, fill: '#0E2439', fontFamily: 'JetBrains Mono' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    border: '1px solid #D8D3C6',
                    fontSize: '12px',
                    fontFamily: 'JetBrains Mono',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar
                  yAxisId="left"
                  dataKey="late_rate_pct"
                  name="Actual Late Rate (%)"
                  fill="#D8D3C6"
                  barSize={36}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="roc_auc"
                  name="ROC-AUC"
                  stroke="#0E2439"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Global SHAP Importance + Ringkasan Data Engineering */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="rounded border border-[#D8D3C6] bg-white p-5 lg:col-span-7">
          <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
            Top-12 Global SHAP Drivers (Test Sample n={shap_global.sample_size.toLocaleString()})
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Mean absolute log-odds contribution, grouped from one-hot columns back to business features.
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapTop12} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EAE6DC" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#4C5D6F', fontFamily: 'JetBrains Mono' }} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={165}
                  tick={{ fontSize: 11, fill: '#0E2439', fontFamily: 'JetBrains Mono' }}
                />
                <Tooltip
                  formatter={(v: number) => [v.toFixed(5), 'Mean |SHAP|']}
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    border: '1px solid #D8D3C6',
                    fontSize: '12px',
                    fontFamily: 'JetBrains Mono',
                  }}
                />
                <Bar dataKey="mean_abs_shap" fill="#0E2439" radius={[0, 2, 2, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded border border-[#D8D3C6] bg-white p-5 lg:col-span-5">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[#0D6E6E]" />
            <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
              Validation Guardrails & Cold-Start Audit
            </h2>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3">
            <div className="rounded bg-[#F4F2EC] p-3">
              <div className="text-[11px] text-[#4C5D6F]">Model Features (T0)</div>
              <div className="font-mono-num text-lg font-semibold text-[#0E2439]">
                {step2_summary.feature_count.total}{' '}
                <span className="text-xs font-normal text-[#4C5D6F]">
                  ({step2_summary.feature_count.numeric}N / {step2_summary.feature_count.categorical}C)
                </span>
              </div>
            </div>
            <div className="rounded bg-[#F4F2EC] p-3">
              <div className="text-[11px] text-[#4C5D6F]">GPS Outliers Cleaned</div>
              <div className="font-mono-num text-lg font-semibold text-[#0E2439]">
                {step2_summary.geo_outliers_removed_outside_brazil}
              </div>
            </div>
            <div className="rounded bg-[#F4F2EC] p-3">
              <div className="text-[11px] text-[#4C5D6F]">Unseen Sellers (Val)</div>
              <div className="font-mono-num text-lg font-semibold text-[#0E2439]">
                {step2_summary.cold_start_stats.val_unseen_sellers_pct}%
              </div>
            </div>
            <div className="rounded bg-[#F4F2EC] p-3">
              <div className="text-[11px] text-[#4C5D6F]">Unseen Sellers (Test)</div>
              <div className="font-mono-num text-lg font-semibold text-[#C84B24]">
                {step2_summary.cold_start_stats.test_unseen_sellers_pct}%
              </div>
            </div>
          </div>

          <ul className="mt-4 space-y-2 border-t border-[#EAE6DC] pt-3 text-xs leading-relaxed text-[#4C5D6F]">
            {leakage_audit.validation_guardrails.map((item) => (
              <li key={item} className="flex gap-2">
                <span className="font-mono-num font-bold text-[#0D6E6E]">•</span>
                <span>{item}</span>
              </li>
            ))}
          </ul>

          <div className="mt-3 rounded border-l-4 border-[#A96B16] bg-[#FCF6E8] p-3 text-xs leading-relaxed text-[#111E2B]">
            <strong>Selection Bias Note:</strong> {leakage_audit.target_definition.selection_bias_note}
          </div>
        </section>
      </div>

      {/* Tabel Blacklist Kolom Pasca-T0 */}
      <section className="rounded border border-[#D8D3C6] bg-white">
        <div className="flex items-center gap-2 border-b border-[#D8D3C6] px-5 py-3.5">
          <ShieldAlert className="h-4 w-4 text-[#C84B24]" />
          <div>
            <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
              Blacklisted Post-T0 Columns (Excluded From Training & Serving)
            </h2>
            <p className="text-xs text-[#4C5D6F]">
              Cutoff boundary: <code className="font-mono-num text-[#0E2439]">{leakage_audit.prediction_cutoff_t0.column}</code>
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="bg-[#F4F2EC] text-[11px] uppercase tracking-wider text-[#4C5D6F]">
              <tr>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Source Table</th>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Excluded Column(s)</th>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Severity</th>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Leakage / Exclusion Rationale</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EAE6DC]">
              {leakage_audit.blacklisted_post_t0_columns.map((item) => (
                <tr key={`${item.table}-${item.column}`} className="hover:bg-[#FAF9F5]">
                  <td className="font-mono-num px-4 py-2.5 font-medium text-[#0E2439]">{item.table}</td>
                  <td className="font-mono-num px-4 py-2.5 text-[#A43817]">{item.column}</td>
                  <td className="px-4 py-2.5">
                    <span
                      className={`rounded-sm px-2 py-0.5 font-mono-num text-[10px] font-semibold uppercase ${
                        item.severity === 'critical'
                          ? 'border border-[#E9B7A7] bg-[#FDF0EC] text-[#A43817]'
                          : item.severity === 'high'
                          ? 'border border-[#E6CE97] bg-[#FCF6E8] text-[#8F5910]'
                          : 'border border-[#D8D3C6] bg-[#F4F2EC] text-[#4C5D6F]'
                      }`}
                    >
                      {item.severity}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-[#4C5D6F]">{item.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
