import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Info,
  Upload,
} from 'lucide-react';
import { predictBatchCsv, predictSampleBatch, predictSingleOrder } from '../api';
import {
  MONTH_LABELS_ID,
  formatCategoryLabel,
  formatFeatureValue,
  getFeatureLabel,
  getPaymentLabel,
  getTierLabel,
} from '../labels';
import type {
  BatchPredictionResponse,
  MetadataResponse,
  SingleOrderPayload,
  SinglePredictionResponse,
} from '../types';

interface PredictViewProps {
  metadata: MetadataResponse;
}

const DEFAULT_FORM: SingleOrderPayload = {
  promised_days: 14,
  total_price: 180,
  total_freight_value: 42,
  seller_state: 'SP',
  customer_state: 'BA',
  primary_category_english: 'bed_bath_table',
  primary_payment_type: 'credit_card',
  total_weight_g: 2400,
  total_volume_cm3: 14000,
  shipping_limit_days: 5,
  item_count: 2,
  unique_sellers: 1,
  approved_month: 3,
};

function tierBadgeClass(tier: string): string {
  if (tier === 'High Risk') return 'bg-[#FDF0EC] text-[#A43817] border border-[#E9B7A7]';
  if (tier === 'Medium Risk') return 'bg-[#FCF6E8] text-[#8F5910] border border-[#E6CE97]';
  return 'bg-[#E9F5F4] text-[#0A5757] border border-[#A8D5D3]';
}

export default function PredictView({ metadata }: PredictViewProps) {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [threshold, setThreshold] = useState<number>(metadata.default_threshold);

  // State simulasi 1 order
  const [form, setForm] = useState<SingleOrderPayload>(
    metadata.presets[0]?.payload ?? DEFAULT_FORM
  );
  const [activePresetId, setActivePresetId] = useState<string | null>(
    metadata.presets[0]?.id ?? null
  );
  const [singleResult, setSingleResult] = useState<SinglePredictionResponse | null>(null);
  const [singleLoading, setSingleLoading] = useState(false);
  const [singleError, setSingleError] = useState<string | null>(null);

  // State unggah banyak order (CSV)
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [tierFilter, setTierFilter] = useState<string>('ALL');

  // Jalankan prediksi awal sekali saat halaman pertama terbuka agar hasil langsung terlihat
  useEffect(() => {
    let active = true;
    setSingleLoading(true);
    predictSingleOrder({ ...form, threshold })
      .then((res) => {
        if (active) setSingleResult(res);
      })
      .catch((err: Error) => {
        if (active) setSingleError(err.message);
      })
      .finally(() => {
        if (active) setSingleLoading(false);
      });
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleSingleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setSingleError(null);
    setSingleLoading(true);
    try {
      const res = await predictSingleOrder({ ...form, threshold });
      setSingleResult(res);
    } catch (err) {
      setSingleError(err instanceof Error ? err.message : 'Gagal menjalankan prediksi.');
    } finally {
      setSingleLoading(false);
    }
  }

  async function applyPreset(id: string, payload: SingleOrderPayload) {
    setActivePresetId(id);
    setForm(payload);
    setSingleError(null);
    setSingleLoading(true);
    try {
      const res = await predictSingleOrder({ ...payload, threshold });
      setSingleResult(res);
    } catch (err) {
      setSingleError(err instanceof Error ? err.message : 'Gagal memuat skenario contoh.');
    } finally {
      setSingleLoading(false);
    }
  }

  async function handleCsvUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setBatchError(null);
    setBatchLoading(true);
    try {
      const res = await predictBatchCsv(file, threshold);
      setBatchResult(res);
      setTierFilter('ALL');
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : 'Gagal membaca file CSV.');
    } finally {
      setBatchLoading(false);
      e.target.value = '';
    }
  }

  async function handleLoadSampleBatch() {
    setBatchError(null);
    setBatchLoading(true);
    try {
      const res = await predictSampleBatch(threshold);
      setBatchResult(res);
      setTierFilter('ALL');
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : 'Gagal memuat 200 data contoh.');
    } finally {
      setBatchLoading(false);
    }
  }

  function handleExportCsv() {
    if (!batchResult) return;
    const cols = batchResult.columns;
    const lines = [
      cols.join(','),
      ...batchResult.rows.map((row) =>
        cols
          .map((col) => {
            const val = row[col as keyof typeof row];
            const str = val === null || val === undefined ? '' : String(val);
            return str.includes(',') || str.includes('"') ? `"${str.replace(/"/g, '""')}"` : str;
          })
          .join(',')
      ),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `deliveriq_hasil_prediksi_batas_${threshold.toFixed(2)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const filteredBatchRows = useMemo(() => {
    if (!batchResult) return [];
    if (tierFilter === 'ALL') return batchResult.rows;
    return batchResult.rows.filter((r) => r.risk_tier === tierFilter);
  }, [batchResult, tierFilter]);

  // Ubah daftar SHAP menjadi label bahasa Indonesia ramah pengguna untuk grafik batang horizontal
  const shapChartData = useMemo(() => {
    if (!singleResult) return [];
    return [...singleResult.top_shap_drivers]
      .reverse()
      .map((d) => ({
        code: d.feature,
        label: getFeatureLabel(d.feature),
        shap: d.shap_value,
        valueText: formatFeatureValue(d.feature, d.feature_value),
      }));
  }, [singleResult]);

  return (
    <div className="space-y-6">
      {/* Header halaman + pengalih mode Cek 1 Order / Cek Banyak Order */}
      <div className="flex flex-col gap-4 border-b border-[#D8D3C6] pb-5 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-2xl">
          <p className="font-mono-num text-[11px] uppercase tracking-wider text-[#4C5D6F]">
            Penilaian Risiko Dini · Tepat Saat Pembayaran Disetujui (T0)
          </p>
          <h1 className="font-display mt-1 text-2xl font-bold tracking-tight text-[#0E2439]">
            Prediksi Risiko Keterlambatan &amp; Alasan Utama
          </h1>
          <p className="mt-1 text-sm text-[#4C5D6F]">
            Masukkan detail pesanan baru untuk mengetahui seberapa besar peluang paket tiba terlambat beserta faktor pendorongnya sebelum barang dikirim ke kurir.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 rounded border border-[#D8D3C6] bg-white px-3 py-1.5 text-xs">
            <span className="text-[#4C5D6F]">Batas Waspada</span>
            <input
              type="number"
              min={0.05}
              max={0.85}
              step={0.01}
              value={threshold}
              onChange={(e) =>
                setThreshold(Math.min(0.85, Math.max(0.05, Number(e.target.value) || 0.15)))
              }
              className="font-mono-num w-14 border-b border-[#0E2439] text-right font-semibold text-[#0E2439] focus:outline-none"
            />
          </div>

          <div className="inline-flex rounded border border-[#D8D3C6] bg-[#EAE6DC] p-0.5 text-xs font-medium">
            <button
              type="button"
              onClick={() => setMode('single')}
              className={`rounded-sm px-3.5 py-1.5 transition ${
                mode === 'single'
                  ? 'bg-[#0E2439] text-white'
                  : 'text-[#4C5D6F] hover:text-[#0E2439]'
              }`}
            >
              Cek 1 Order
            </button>
            <button
              type="button"
              onClick={() => setMode('batch')}
              className={`rounded-sm px-3.5 py-1.5 transition ${
                mode === 'batch'
                  ? 'bg-[#0E2439] text-white'
                  : 'text-[#4C5D6F] hover:text-[#0E2439]'
              }`}
            >
              Cek Banyak Order (CSV)
            </button>
          </div>
        </div>
      </div>

      {mode === 'single' ? (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Panel kiri: Form input kondisi order saat T0 */}
          <section className="rounded border border-[#D8D3C6] bg-white p-5 lg:col-span-5">
            <div className="mb-3">
              <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
                1. Data Pesanan Baru
              </h2>
              <p className="mt-0.5 text-xs text-[#4C5D6F]">
                Pilih salah satu contoh cepat di bawah atau ubah angkanya sesuai skenario yang ingin diuji.
              </p>
            </div>

            {/* Pilihan skenario contoh */}
            <div className="mb-5 flex flex-wrap gap-1.5">
              {metadata.presets.map((preset) => {
                const selected = activePresetId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => applyPreset(preset.id, preset.payload)}
                    className={`rounded border px-2.5 py-1.5 text-left text-xs font-medium transition ${
                      selected
                        ? 'border-[#0E2439] bg-[#0E2439] text-white'
                        : 'border-[#D8D3C6] bg-[#F4F2EC] text-[#0E2439] hover:border-[#0E2439] hover:bg-white'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>

            <form
              onSubmit={handleSingleSubmit}
              onChange={() => setActivePresetId(null)}
              className="space-y-4"
            >
              {/* Grup rute */}
              <div className="grid grid-cols-2 gap-3">
                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Provinsi Penjual (Asal)</span>
                  <select
                    value={form.seller_state}
                    onChange={(e) => setForm({ ...form, seller_state: e.target.value })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] bg-white px-2.5 py-2 font-mono-num text-sm text-[#111E2B] focus:border-[#0E2439] focus:outline-none"
                  >
                    {metadata.states.map((st) => (
                      <option key={st} value={st}>
                        {st}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Provinsi Pembeli (Tujuan)</span>
                  <select
                    value={form.customer_state}
                    onChange={(e) => setForm({ ...form, customer_state: e.target.value })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] bg-white px-2.5 py-2 font-mono-num text-sm text-[#111E2B] focus:border-[#0E2439] focus:outline-none"
                  >
                    {metadata.states.map((st) => (
                      <option key={st} value={st}>
                        {st}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              {/* Grup jadwal & SLA */}
              <div className="grid grid-cols-3 gap-3">
                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Janji SLA (hari)</span>
                  <input
                    type="number"
                    min={1}
                    max={120}
                    step={0.5}
                    value={form.promised_days}
                    onChange={(e) => setForm({ ...form, promised_days: Number(e.target.value) })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] px-2.5 py-2 font-mono-num text-sm focus:border-[#0E2439] focus:outline-none"
                  />
                </label>

                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Batas Kirim (hari)</span>
                  <input
                    type="number"
                    min={1}
                    max={60}
                    step={0.5}
                    value={form.shipping_limit_days}
                    onChange={(e) => setForm({ ...form, shipping_limit_days: Number(e.target.value) })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] px-2.5 py-2 font-mono-num text-sm focus:border-[#0E2439] focus:outline-none"
                  />
                </label>

                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Bulan Order</span>
                  <select
                    value={form.approved_month}
                    onChange={(e) => setForm({ ...form, approved_month: Number(e.target.value) })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] bg-white px-2 py-2 text-xs text-[#111E2B] focus:border-[#0E2439] focus:outline-none"
                  >
                    {Object.entries(MONTH_LABELS_ID).map(([num, name]) => (
                      <option key={num} value={Number(num)}>
                        {name}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              {/* Grup harga & ongkir */}
              <div className="grid grid-cols-2 gap-3">
                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Total Harga Barang (BRL)</span>
                  <input
                    type="number"
                    min={1}
                    step={1}
                    value={form.total_price}
                    onChange={(e) => setForm({ ...form, total_price: Number(e.target.value) })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] px-2.5 py-2 font-mono-num text-sm focus:border-[#0E2439] focus:outline-none"
                  />
                </label>

                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Total Ongkir (BRL)</span>
                  <input
                    type="number"
                    min={0}
                    step={0.5}
                    value={form.total_freight_value}
                    onChange={(e) => setForm({ ...form, total_freight_value: Number(e.target.value) })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] px-2.5 py-2 font-mono-num text-sm focus:border-[#0E2439] focus:outline-none"
                  />
                </label>
              </div>

              {/* Grup fisik paket */}
              <div className="grid grid-cols-3 gap-3">
                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Berat (gram)</span>
                  <input
                    type="number"
                    min={0}
                    step={50}
                    value={form.total_weight_g}
                    onChange={(e) => setForm({ ...form, total_weight_g: Number(e.target.value) })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] px-2.5 py-2 font-mono-num text-sm focus:border-[#0E2439] focus:outline-none"
                  />
                </label>

                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Volume (cm³)</span>
                  <input
                    type="number"
                    min={0}
                    step={250}
                    value={form.total_volume_cm3}
                    onChange={(e) => setForm({ ...form, total_volume_cm3: Number(e.target.value) })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] px-2.5 py-2 font-mono-num text-sm focus:border-[#0E2439] focus:outline-none"
                  />
                </label>

                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Jumlah Item</span>
                  <input
                    type="number"
                    min={1}
                    max={25}
                    value={form.item_count}
                    onChange={(e) => setForm({ ...form, item_count: Number(e.target.value) })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] px-2.5 py-2 font-mono-num text-sm focus:border-[#0E2439] focus:outline-none"
                  />
                </label>
              </div>

              {/* Grup kategori & pembayaran */}
              <div className="grid grid-cols-2 gap-3">
                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Kategori Produk</span>
                  <select
                    value={form.primary_category_english}
                    onChange={(e) => setForm({ ...form, primary_category_english: e.target.value })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] bg-white px-2.5 py-2 text-xs text-[#111E2B] focus:border-[#0E2439] focus:outline-none"
                  >
                    {metadata.top_categories.map((cat) => (
                      <option key={cat} value={cat}>
                        {formatCategoryLabel(cat)}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block text-xs">
                  <span className="font-medium text-[#111E2B]">Metode Pembayaran</span>
                  <select
                    value={form.primary_payment_type}
                    onChange={(e) => setForm({ ...form, primary_payment_type: e.target.value })}
                    className="mt-1 w-full rounded border border-[#D8D3C6] bg-white px-2.5 py-2 text-xs text-[#111E2B] focus:border-[#0E2439] focus:outline-none"
                  >
                    {metadata.payment_types.map((pay) => (
                      <option key={pay} value={pay}>
                        {getPaymentLabel(pay)}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              {singleError && (
                <div className="rounded border border-[#E9B7A7] bg-[#FDF0EC] px-3 py-2 text-xs text-[#A43817]">
                  {singleError}
                </div>
              )}

              <button
                type="submit"
                disabled={singleLoading}
                className="flex w-full items-center justify-center gap-2 rounded bg-[#C84B24] px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-[#AE3F1C] disabled:opacity-60"
              >
                {singleLoading ? 'Menghitung Risiko...' : 'Hitung Risiko Keterlambatan'}
                <ArrowRight className="h-4 w-4" />
              </button>
            </form>
          </section>

          {/* Panel kanan: Hasil penilaian risiko + SHAP lokal */}
          <section className="space-y-5 lg:col-span-7">
            {singleResult && (
              <>
                <div className="rounded border border-[#D8D3C6] bg-white p-5">
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div>
                      <p className="font-mono-num text-[11px] uppercase tracking-wider text-[#4C5D6F]">
                        2. Hasil Prediksi Model
                      </p>
                      <div className="mt-1 flex items-baseline gap-3">
                        <span className="font-mono-num text-4xl font-bold tracking-tight text-[#0E2439]">
                          {singleResult.risk_pct.toFixed(1)}%
                        </span>
                        <span
                          className={`rounded-sm px-2.5 py-0.5 text-xs font-semibold ${tierBadgeClass(
                            singleResult.risk_tier
                          )}`}
                        >
                          {getTierLabel(singleResult.risk_tier)}
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs text-[#4C5D6F]">
                        Peluang terlambat{' '}
                        <strong className="font-mono-num text-[#0E2439]">
                          {singleResult.risk_pct.toFixed(1)}%
                        </strong>{' '}
                        {singleResult.predicted_late === 1
                          ? `melewati batas waspada ${(singleResult.threshold_used * 100).toFixed(0)}%, sehingga perlu tindak lanjut pra-kirim.`
                          : `masih di bawah batas waspada ${(singleResult.threshold_used * 100).toFixed(0)}%.`}
                      </p>
                    </div>

                    <div className="rounded bg-[#F4F2EC] px-3 py-2 text-right font-mono-num text-xs text-[#4C5D6F]">
                      <div>
                        Rute:{' '}
                        <span className="font-semibold text-[#0E2439]">
                          {form.seller_state} → {form.customer_state}
                        </span>
                      </div>
                      <div className="mt-0.5">
                        Batas Waspada:{' '}
                        <span className="font-semibold text-[#0E2439]">
                          {(singleResult.threshold_used * 100).toFixed(0)}%
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* Meteran visual risiko beserta penanda posisi batas waspada */}
                  <div className="mt-4">
                    <div className="relative h-3.5 w-full overflow-hidden rounded-sm bg-[#EAE6DC]">
                      <div
                        className="h-full transition-all duration-300"
                        style={{
                          width: `${Math.min(100, singleResult.risk_pct)}%`,
                          backgroundColor:
                            singleResult.risk_tier === 'High Risk'
                              ? '#C84B24'
                              : singleResult.risk_tier === 'Medium Risk'
                              ? '#B7791F'
                              : '#0D6E6E',
                        }}
                      />
                      <div
                        className="absolute top-0 bottom-0 w-0.5 bg-[#0E2439]"
                        style={{ left: `${Math.min(99, singleResult.threshold_used * 100)}%` }}
                        title={`Batas waspada ${(singleResult.threshold_used * 100).toFixed(0)}%`}
                      />
                    </div>
                    <div className="mt-1 flex justify-between font-mono-num text-[11px] text-[#4C5D6F]">
                      <span>0% (Aman)</span>
                      <span>Garis Batas {(singleResult.threshold_used * 100).toFixed(0)}%</span>
                      <span>100% (Sangat Berisiko)</span>
                    </div>
                  </div>

                  {/* Kotak saran tindakan operasional */}
                  <div className="mt-4 flex items-start gap-2.5 rounded-sm border-l-4 border-[#0E2439] bg-[#F4F2EC] p-3.5 text-xs leading-relaxed text-[#111E2B]">
                    {singleResult.risk_tier === 'High Risk' ? (
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#C84B24]" />
                    ) : (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#0D6E6E]" />
                    )}
                    <div>
                      <span className="font-semibold text-[#0E2439]">Saran Tindakan Tim Operasional: </span>
                      {singleResult.recommended_action}
                    </div>
                  </div>

                  {/* Strip fitur yang otomatis dihitung sistem */}
                  <div className="mt-4 grid grid-cols-2 gap-3 border-t border-[#EAE6DC] pt-4 sm:grid-cols-4">
                    <div>
                      <div className="text-[11px] text-[#4C5D6F]">Perkiraan Jarak</div>
                      <div className="font-mono-num text-sm font-semibold text-[#0E2439]">
                        {singleResult.derived_features.haversine_distance_km !== null
                          ? `${Math.round(singleResult.derived_features.haversine_distance_km).toLocaleString('id-ID')} km`
                          : 'Tidak ada'}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[#4C5D6F]">Rasio Ongkir</div>
                      <div className="font-mono-num text-sm font-semibold text-[#0E2439]">
                        {(singleResult.derived_features.freight_ratio * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[#4C5D6F]">Riwayat Telat Rute</div>
                      <div className="font-mono-num text-sm font-semibold text-[#0E2439]">
                        {(singleResult.derived_features.route_hist_late_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[#4C5D6F]">Rata-rata Penjual</div>
                      <div className="font-mono-num text-sm font-semibold text-[#0E2439]">
                        {(singleResult.derived_features.seller_hist_late_rate * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                </div>

                {/* Grafik 5 Alasan Utama (SHAP Lokal) */}
                <div className="rounded border border-[#D8D3C6] bg-white p-5">
                  <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
                        3. Kenapa Risikonya Segini? (Top-5 Alasan SHAP)
                      </h2>
                      <p className="mt-0.5 text-xs text-[#4C5D6F]">
                        Batang merah mendorong risiko telat <strong>naik</strong>, batang hijau-biru membantu risiko <strong>turun</strong>.
                      </p>
                    </div>
                    <div className="flex items-center gap-3 text-[11px] text-[#4C5D6F]">
                      <span className="flex items-center gap-1.5">
                        <span className="inline-block h-2.5 w-2.5 rounded-xs bg-[#C84B24]" /> Menaikkan risiko
                      </span>
                      <span className="flex items-center gap-1.5">
                        <span className="inline-block h-2.5 w-2.5 rounded-xs bg-[#0D6E6E]" /> Menurunkan risiko
                      </span>
                    </div>
                  </div>

                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={shapChartData}
                        layout="vertical"
                        margin={{ top: 4, right: 24, left: 6, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#EAE6DC" horizontal={false} />
                        <XAxis
                          type="number"
                          tick={{ fontSize: 11, fill: '#4C5D6F', fontFamily: 'JetBrains Mono' }}
                        />
                        <YAxis
                          type="category"
                          dataKey="label"
                          width={175}
                          tick={{ fontSize: 11, fill: '#0E2439', fontFamily: 'IBM Plex Sans' }}
                        />
                        <ReferenceLine x={0} stroke="#0E2439" strokeWidth={1.2} />
                        <Tooltip
                          formatter={(val: number) => [
                            val >= 0 ? `+${val.toFixed(3)} (naikkan risiko)` : `${val.toFixed(3)} (turunkan risiko)`,
                            'Dampak SHAP',
                          ]}
                          contentStyle={{
                            backgroundColor: '#FFFFFF',
                            border: '1px solid #D8D3C6',
                            fontSize: '12px',
                          }}
                        />
                        <Bar dataKey="shap" radius={[2, 2, 2, 2]}>
                          {shapChartData.map((entry) => (
                            <Cell
                              key={entry.code}
                              fill={entry.shap >= 0 ? '#C84B24' : '#0D6E6E'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="mt-3 divide-y divide-[#EAE6DC] border-t border-[#EAE6DC] text-xs">
                    {singleResult.top_shap_drivers.map((d) => (
                      <div key={d.feature} className="flex items-center justify-between gap-2 py-2">
                        <div>
                          <span className="font-medium text-[#0E2439]">
                            {getFeatureLabel(d.feature)}
                          </span>
                          <span className="ml-2 rounded-sm bg-[#F4F2EC] px-1.5 py-0.5 font-mono-num text-[11px] text-[#4C5D6F]">
                            {formatFeatureValue(d.feature, d.feature_value)}
                          </span>
                        </div>
                        <span
                          className={`font-mono-num shrink-0 font-semibold ${
                            d.shap_value >= 0 ? 'text-[#C84B24]' : 'text-[#0D6E6E]'
                          }`}
                        >
                          {d.shap_value >= 0 ? `+${d.shap_value.toFixed(3)}` : d.shap_value.toFixed(3)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </section>
        </div>
      ) : (
        /* Mode Cek Banyak Order (Batch CSV) */
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 rounded border border-[#D8D3C6] bg-white p-5 md:grid-cols-12 md:items-center">
            <div className="md:col-span-7">
              <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
                Unggah File CSV untuk Cek Banyak Order Sekaligus
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-[#4C5D6F]">
                File CSV minimal harus memiliki 5 kolom wajib:{' '}
                <code className="font-mono-num text-[#0E2439]">
                  promised_days, total_price, total_freight_value, seller_state, customer_state
                </code>
                . Kolom lain yang tidak relevan atau terjadi setelah pengiriman akan otomatis diabaikan agar bebas kebocoran data.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5 md:col-span-5 md:justify-end">
              <label className="inline-flex cursor-pointer items-center gap-2 rounded bg-[#0E2439] px-4 py-2 text-xs font-semibold text-white transition hover:bg-[#193A59]">
                <Upload className="h-3.5 w-3.5" />
                Pilih File CSV
                <input type="file" accept=".csv" onChange={handleCsvUpload} className="hidden" />
              </label>

              <button
                type="button"
                onClick={handleLoadSampleBatch}
                disabled={batchLoading}
                className="inline-flex items-center gap-2 rounded border border-[#0E2439] bg-white px-3.5 py-2 text-xs font-semibold text-[#0E2439] transition hover:bg-[#F4F2EC] disabled:opacity-60"
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                {batchLoading ? 'Memproses...' : 'Coba 200 Data Contoh'}
              </button>
            </div>
          </div>

          {!batchResult && !batchError && (
            <div className="flex items-start gap-2.5 rounded border border-[#D8D3C6] bg-[#FAF9F5] p-4 text-xs text-[#4C5D6F]">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#0E2439]" />
              <span>
                Belum punya file CSV siap pakai? Klik tombol <strong>Coba 200 Data Contoh</strong> di atas untuk langsung menguji prediksi massal pada 200 pesanan nyata dari data uji Olist.
              </span>
            </div>
          )}

          {batchError && (
            <div className="rounded border border-[#E9B7A7] bg-[#FDF0EC] px-4 py-3 text-xs text-[#A43817]">
              <strong>Validasi CSV Gagal:</strong> {batchError}
            </div>
          )}

          {batchResult && (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded border border-[#D8D3C6] bg-white p-4">
                  <div className="text-xs text-[#4C5D6F]">Total Order Dicek</div>
                  <div className="font-mono-num mt-1 text-2xl font-bold text-[#0E2439]">
                    {batchResult.summary.total_orders.toLocaleString('id-ID')}
                  </div>
                </div>
                <div className="rounded border border-[#E9B7A7] bg-[#FDF0EC] p-4">
                  <div className="text-xs text-[#A43817]">Risiko Tinggi</div>
                  <div className="font-mono-num mt-1 text-2xl font-bold text-[#A43817]">
                    {batchResult.summary.high_risk_count.toLocaleString('id-ID')}{' '}
                    <span className="text-xs font-normal">({batchResult.summary.high_risk_pct}%)</span>
                  </div>
                </div>
                <div className="rounded border border-[#D8D3C6] bg-white p-4">
                  <div className="text-xs text-[#4C5D6F]">Perlu Dipantau</div>
                  <div className="font-mono-num mt-1 text-2xl font-bold text-[#8F5910]">
                    {batchResult.summary.medium_risk_count.toLocaleString('id-ID')}
                  </div>
                </div>
                <div className="rounded border border-[#D8D3C6] bg-white p-4">
                  <div className="text-xs text-[#4C5D6F]">Rata-rata Peluang Telat</div>
                  <div className="font-mono-num mt-1 text-2xl font-bold text-[#0E2439]">
                    {batchResult.summary.mean_risk_pct.toFixed(2)}%
                  </div>
                </div>
              </div>

              <div className="rounded border border-[#D8D3C6] bg-white">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#D8D3C6] px-4 py-3">
                  <div className="flex flex-wrap items-center gap-1.5 text-xs">
                    {[
                      { id: 'ALL', label: 'Semua' },
                      { id: 'High Risk', label: 'Risiko Tinggi' },
                      { id: 'Medium Risk', label: 'Perlu Dipantau' },
                      { id: 'Low Risk', label: 'Risiko Rendah' },
                    ].map((tier) => (
                      <button
                        key={tier.id}
                        type="button"
                        onClick={() => setTierFilter(tier.id)}
                        className={`rounded-sm px-2.5 py-1 font-medium transition ${
                          tierFilter === tier.id
                            ? 'bg-[#0E2439] text-white'
                            : 'bg-[#F4F2EC] text-[#4C5D6F] hover:text-[#0E2439]'
                        }`}
                      >
                        {tier.label}
                      </button>
                    ))}
                    <span className="ml-2 font-mono-num text-[#4C5D6F]">
                      Menampilkan {filteredBatchRows.length} baris
                    </span>
                  </div>

                  <button
                    type="button"
                    onClick={handleExportCsv}
                    className="inline-flex items-center gap-1.5 rounded bg-[#C84B24] px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-[#AE3F1C]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Unduh Hasil CSV
                  </button>
                </div>

                <div className="max-h-[440px] overflow-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="sticky top-0 bg-[#F4F2EC] text-[11px] uppercase tracking-wider text-[#4C5D6F]">
                      <tr>
                        <th className="border-b border-[#D8D3C6] px-3 py-2.5">ID Order</th>
                        <th className="border-b border-[#D8D3C6] px-3 py-2.5">Rute</th>
                        <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">SLA (hari)</th>
                        <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Jarak (km)</th>
                        <th className="border-b border-[#D8D3C6] px-3 py-2.5 text-right">Risiko</th>
                        <th className="border-b border-[#D8D3C6] px-3 py-2.5">Kategori</th>
                        <th className="border-b border-[#D8D3C6] px-3 py-2.5">Saran Aksi</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#EAE6DC]">
                      {filteredBatchRows.slice(0, 150).map((row, idx) => (
                        <tr key={`${row.order_id ?? idx}`} className="hover:bg-[#FAF9F5]">
                          <td className="font-mono-num px-3 py-2 text-[#0E2439]">
                            {row.order_id ? `${row.order_id.slice(0, 10)}...` : `BARIS-${idx + 1}`}
                          </td>
                          <td className="font-mono-num px-3 py-2 font-medium text-[#0E2439]">
                            {row.seller_state} → {row.customer_state}
                          </td>
                          <td className="font-mono-num px-3 py-2 text-right">
                            {row.promised_days !== null && row.promised_days !== undefined
                              ? row.promised_days.toFixed(1)
                              : '-'}
                          </td>
                          <td className="font-mono-num px-3 py-2 text-right">
                            {row.haversine_distance_km !== null && row.haversine_distance_km !== undefined
                              ? Math.round(row.haversine_distance_km).toLocaleString('id-ID')
                              : '-'}
                          </td>
                          <td className="font-mono-num px-3 py-2 text-right font-semibold text-[#0E2439]">
                            {row.risk_pct.toFixed(1)}%
                          </td>
                          <td className="px-3 py-2">
                            <span
                              className={`inline-block rounded-sm px-2 py-0.5 text-[11px] font-semibold ${tierBadgeClass(
                                row.risk_tier
                              )}`}
                            >
                              {getTierLabel(row.risk_tier)}
                            </span>
                          </td>
                          <td className="max-w-xs truncate px-3 py-2 text-[#4C5D6F]" title={row.recommended_action}>
                            {row.recommended_action}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
