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
import { LEAKAGE_REASON_ID, getFeatureLabel } from '../labels';
import type { DiagnosticsResponse } from '../types';

interface DiagnosticsViewProps {
  data: DiagnosticsResponse;
}

const MODEL_LABELS: Record<string, string> = {
  dummy_prior: 'Dummy Baseline (Tebakan Rata-rata)',
  logistic_regression: 'Logistic Regression (Balanced)',
  random_forest: 'Random Forest (Balanced)',
  hist_gbdt: 'HistGradientBoosting (Native Log-Loss)',
};

const GUARDRAILS_ID = [
  'Semua tabel item, produk, dan pembayaran diringkas ke level 1 baris = 1 order sebelum digabung agar tidak terjadi duplikasi baris.',
  'Data dibagi secara kronologis (70% Train / 15% Validation / 15% Test) berdasarkan order_approved_at sebelum imputasi median, encoding, maupun scaling.',
  'Riwayat telat penjual & rute di dalam Train hanya melihat order masa lalu (expanding window), dan memakai lookup beku dengan smoothing untuk data masa depan.',
];

export default function DiagnosticsView({ data }: DiagnosticsViewProps) {
  const { metrics, shap_global, leakage_audit, step2_summary } = data;
  const modelOrder = ['dummy_prior', 'logistic_regression', 'random_forest', 'hist_gbdt'];
  const winnerKey = metrics.selected_model in metrics.test_metrics ? metrics.selected_model : 'hist_gbdt';

  const calibrationChartData = metrics.calibration_bins_test.mean_predicted_prob.map((pred, idx) => ({
    predicted: Number((pred * 100).toFixed(2)),
    actual: Number((metrics.calibration_bins_test.fraction_of_positives[idx] * 100).toFixed(2)),
    perfect: Number((pred * 100).toFixed(2)),
  }));

  const shapTop12 = shap_global.grouped_feature_importance
    .slice(0, 12)
    .reverse()
    .map((item) => ({
      ...item,
      label: getFeatureLabel(item.feature),
    }));

  return (
    <div className="space-y-6">
      <div className="max-w-3xl border-b border-[#D8D3C6] pb-5">
        <p className="font-mono-num text-[11px] uppercase tracking-wider text-[#4C5D6F]">
          Validasi Kronologis · {metrics.dataset_sizes.train.toLocaleString('id-ID')} Train / {metrics.dataset_sizes.val.toLocaleString('id-ID')} Val / {metrics.dataset_sizes.test.toLocaleString('id-ID')} Test
        </p>
        <h1 className="font-display mt-1 text-2xl font-bold tracking-tight text-[#0E2439]">
          Evaluasi Model, Analisis Pergeseran Waktu &amp; Audit Anti-Leakage
        </h1>
        <p className="mt-1 text-sm text-[#4C5D6F]">
          Transparansi penuh tentang perbandingan 4 kandidat model, kejujuran angka probabilitas, perubahan pola keterlambatan per bulan, serta daftar kolom yang dibuang agar model tidak mencontek masa depan.
        </p>
      </div>

      {/* Tabel perbandingan 4 model */}
      <section className="rounded border border-[#D8D3C6] bg-white">
        <div className="border-b border-[#D8D3C6] px-5 py-3.5">
          <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
            Perbandingan 4 Model (Patokan Utama: Validation PR-AUC)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Karena kelas telat minoritas (8,11%), PR-AUC dan Brier Score lebih jujur daripada Accuracy biasa. Model pemenang dipilih di Validation lalu diuji sekali di Test Set.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="bg-[#F4F2EC] text-[11px] uppercase tracking-wider text-[#4C5D6F]">
              <tr>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Kandidat Model</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Val PR-AUC</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Val ROC-AUC</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Val Brier</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Test PR-AUC</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Test ROC-AUC</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Test Brier</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Test F1 (Batas)</th>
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
                          TERPILIH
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

      {/* Kurva Kalibrasi + Tren Pergeseran Bulanan */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="rounded border border-[#D8D3C6] bg-white p-5">
          <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
            Kurva Kalibrasi Probabilitas (Data Uji)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Mengukur kejujuran angka probabilitas. Model terpilih mencapai Brier Score{' '}
            <strong className="font-mono-num text-[#0E2439]">
              {metrics.test_metrics[winnerKey].brier_score.toFixed(4)}
            </strong>{' '}
            (semakin kecil semakin baik), jauh lebih jujur dibanding Logistic Regression ({metrics.test_metrics.logistic_regression.brier_score.toFixed(4)}).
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
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line
                  type="monotone"
                  dataKey="perfect"
                  name="Garis Kalibrasi Ideal"
                  stroke="#94A3B8"
                  strokeDasharray="4 4"
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="actual"
                  name="Kejadian Telat Aktual (%)"
                  stroke="#C84B24"
                  strokeWidth={2.2}
                  dot={{ r: 3.5 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded border border-[#D8D3C6] bg-white p-5">
          <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
            Analisis Pergeseran Waktu (Temporal Drift)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Performa stabil di Juni (ROC 0,73) &amp; Juli (ROC 0,68), lalu turun di Agustus 2018 saat tingkat telat melonjak mendadak ke 10,58%—bukti perlunya pemantauan dan latihan ulang berkala.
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
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar
                  yAxisId="left"
                  dataKey="late_rate_pct"
                  name="Tingkat Telat Aktual (%)"
                  fill="#D8D3C6"
                  barSize={36}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="roc_auc"
                  name="ROC-AUC Model"
                  stroke="#0E2439"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Top-12 Global SHAP + Ringkasan Pengamanan Data */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="rounded border border-[#D8D3C6] bg-white p-5 lg:col-span-7">
          <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
            12 Faktor Pendorong Utama Secara Global (SHAP)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Rata-rata besarnya pengaruh setiap fitur terhadap prediksi model pada {shap_global.sample_size.toLocaleString('id-ID')} sampel data uji.
          </p>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapTop12} layout="vertical" margin={{ top: 4, right: 20, left: 6, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EAE6DC" horizontal={false} />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#4C5D6F', fontFamily: 'JetBrains Mono' }} />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={185}
                  tick={{ fontSize: 11, fill: '#0E2439', fontFamily: 'IBM Plex Sans' }}
                />
                <Tooltip
                  formatter={(v: number) => [v.toFixed(4), 'Rata-rata |SHAP|']}
                  contentStyle={{
                    backgroundColor: '#FFFFFF',
                    border: '1px solid #D8D3C6',
                    fontSize: '12px',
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
            <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
              Pengamanan Pipeline &amp; Penjual Baru
            </h2>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3">
            <div className="rounded bg-[#F4F2EC] p-3">
              <div className="text-[11px] text-[#4C5D6F]">Jumlah Fitur T0</div>
              <div className="font-mono-num text-lg font-bold text-[#0E2439]">
                {step2_summary.feature_count.total}{' '}
                <span className="text-xs font-normal text-[#4C5D6F]">
                  ({step2_summary.feature_count.numeric} angka, {step2_summary.feature_count.categorical} kat.)
                </span>
              </div>
            </div>
            <div className="rounded bg-[#F4F2EC] p-3">
              <div className="text-[11px] text-[#4C5D6F]">Outlier GPS Dibersihkan</div>
              <div className="font-mono-num text-lg font-bold text-[#0E2439]">
                {step2_summary.geo_outliers_removed_outside_brazil} baris
              </div>
            </div>
            <div className="rounded bg-[#F4F2EC] p-3">
              <div className="text-[11px] text-[#4C5D6F]">Penjual Baru (Val)</div>
              <div className="font-mono-num text-lg font-bold text-[#0E2439]">
                {step2_summary.cold_start_stats.val_unseen_sellers_pct}%
              </div>
            </div>
            <div className="rounded bg-[#F4F2EC] p-3">
              <div className="text-[11px] text-[#4C5D6F]">Penjual Baru (Test)</div>
              <div className="font-mono-num text-lg font-bold text-[#C84B24]">
                {step2_summary.cold_start_stats.test_unseen_sellers_pct}%
              </div>
            </div>
          </div>

          <ul className="mt-4 space-y-2 border-t border-[#EAE6DC] pt-3 text-xs leading-relaxed text-[#4C5D6F]">
            {GUARDRAILS_ID.map((item) => (
              <li key={item} className="flex gap-2">
                <span className="font-mono-num font-bold text-[#0D6E6E]">•</span>
                <span>{item}</span>
              </li>
            ))}
          </ul>

          <div className="mt-3 rounded border-l-4 border-[#A96B16] bg-[#FCF6E8] p-3 text-xs leading-relaxed text-[#111E2B]">
            <strong>Catatan Bias Seleksi:</strong> Model hanya dilatih pada order yang berstatus selesai (<em>delivered</em>, 97% populasi) agar label telat/tepat waktu pasti diketahui, sedangkan 3% order batal/belum selesai dikecualikan.
          </div>
        </section>
      </div>

      {/* Tabel Daftar Hitam Anti-Kebocoran Data */}
      <section className="rounded border border-[#D8D3C6] bg-white">
        <div className="flex items-center gap-2 border-b border-[#D8D3C6] px-5 py-3.5">
          <ShieldAlert className="h-4 w-4 text-[#C84B24]" />
          <div>
            <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
              Daftar Kolom yang Dibuang (Anti-Kebocoran Data Pasca-T0)
            </h2>
            <p className="text-xs text-[#4C5D6F]">
              Titik potong waktu prediksi: <code className="font-mono-num text-[#0E2439]">{leakage_audit.prediction_cutoff_t0.column}</code> (saat pembayaran disetujui)
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="bg-[#F4F2EC] text-[11px] uppercase tracking-wider text-[#4C5D6F]">
              <tr>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Tabel Sumber</th>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Kolom Dibuang</th>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Risiko</th>
                <th className="border-b border-[#D8D3C6] px-4 py-2.5">Alasan Kenapa Dibuang</th>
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
                      {item.severity === 'critical'
                        ? 'KRITIS'
                        : item.severity === 'high'
                        ? 'TINGGI'
                        : 'DI LUAR RUANG LINGKUP'}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-[#4C5D6F]">
                    {LEAKAGE_REASON_ID[item.column] ?? item.reason}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
