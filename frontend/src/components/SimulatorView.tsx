import { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { SimulatorResponse } from '../types';

interface SimulatorViewProps {
  data: SimulatorResponse;
}

export default function SimulatorView({ data }: SimulatorViewProps) {
  const [threshold, setThreshold] = useState<number>(data.recommended_threshold);
  const [onlyFlagged, setOnlyFlagged] = useState<boolean>(true);

  // Hitung Confusion Matrix & beban kerja operasional secara instan di browser untuk seluruh 14.469 order Test Set
  const stats = useMemo(() => {
    let tp = 0;
    let fp = 0;
    let fn = 0;
    let tn = 0;
    const { y_true, y_prob } = data;
    for (let i = 0; i < y_true.length; i++) {
      const predLate = y_prob[i] >= threshold;
      const actualLate = y_true[i] === 1;
      if (predLate && actualLate) tp++;
      else if (predLate && !actualLate) fp++;
      else if (!predLate && actualLate) fn++;
      else tn++;
    }
    const flagged = tp + fp;
    const precision = flagged > 0 ? tp / flagged : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const workloadPct = (flagged / y_true.length) * 100;
    return { tp, fp, fn, tn, flagged, precision, recall, f1, workloadPct };
  }, [data, threshold]);

  // Kurva perbandingan Recall, Precision, dan Beban Inspeksi dari batas 0.05 sampai 0.50
  const curveData = useMemo(() => {
    const points = [];
    for (let t = 5; t <= 50; t += 2) {
      const thr = t / 100;
      let tp = 0;
      let fp = 0;
      let fn = 0;
      for (let i = 0; i < data.y_true.length; i++) {
        const pred = data.y_prob[i] >= thr;
        const actual = data.y_true[i] === 1;
        if (pred && actual) tp++;
        else if (pred && !actual) fp++;
        else if (!pred && actual) fn++;
      }
      const flagged = tp + fp;
      points.push({
        threshold: Number(thr.toFixed(2)),
        recallPct: Number(((tp / Math.max(1, tp + fn)) * 100).toFixed(1)),
        precisionPct: Number(((tp / Math.max(1, flagged)) * 100).toFixed(1)),
        flaggedPct: Number(((flagged / data.y_true.length) * 100).toFixed(1)),
      });
    }
    return points;
  }, [data]);

  const queueRows = useMemo(() => {
    if (!onlyFlagged) return data.top_orders.slice(0, 60);
    return data.top_orders.filter((o) => o.y_prob >= threshold).slice(0, 60);
  }, [data.top_orders, onlyFlagged, threshold]);

  return (
    <div className="space-y-6">
      <div className="max-w-3xl border-b border-[#D8D3C6] pb-5">
        <p className="font-mono-num text-[11px] uppercase tracking-wider text-[#4C5D6F]">
          Simulasi Data Uji Masa Depan · {data.total_orders.toLocaleString('id-ID')} Order ({data.total_actual_late.toLocaleString('id-ID')} Telat / {data.base_late_rate_pct}%)
        </p>
        <h1 className="font-display mt-1 text-2xl font-bold tracking-tight text-[#0E2439]">
          Simulator Batas Risiko &amp; Beban Kerja Operasional
        </h1>
        <p className="mt-1 text-sm text-[#4C5D6F]">
          Geser batas kewaspadaan untuk melihat langsung keseimbangan antara jumlah paket telat yang berhasil dicegah dibanding jumlah paket tepat waktu yang ikut terkena pemeriksaan manual.
        </p>
      </div>

      {/* Panel kontrol slider threshold */}
      <section className="rounded border border-[#D8D3C6] bg-white p-5">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wide text-[#4C5D6F]">
              Batas Kewaspadaan Aktif
            </div>
            <div className="mt-1 flex items-baseline gap-2.5">
              <span className="font-mono-num text-3xl font-bold text-[#0E2439]">
                {(threshold * 100).toFixed(0)}%
              </span>
              <span className="text-xs text-[#4C5D6F]">
                Tandai order berisiko jika peluang telat &ge; {(threshold * 100).toFixed(0)}% (threshold {threshold.toFixed(2)})
              </span>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 text-xs">
            {[
              { label: 'Audit Ketat (9%)', val: 0.09 },
              { label: `Rekomendasi F1 (${(data.recommended_threshold * 100).toFixed(0)}%)`, val: data.recommended_threshold },
              { label: 'Beban Ringan (25%)', val: 0.25 },
            ].map((preset) => (
              <button
                key={preset.label}
                type="button"
                onClick={() => setThreshold(preset.val)}
                className={`rounded border px-3 py-1.5 font-medium transition ${
                  Math.abs(threshold - preset.val) < 0.005
                    ? 'border-[#0E2439] bg-[#0E2439] text-white'
                    : 'border-[#D8D3C6] bg-[#F4F2EC] text-[#0E2439] hover:border-[#0E2439]'
                }`}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-4">
          <input
            type="range"
            min={0.05}
            max={0.6}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="dispatch-slider w-full"
          />
          <div className="mt-1 flex justify-between font-mono-num text-[11px] text-[#4C5D6F]">
            <span>5% (Tangkap lebih banyak, tim lebih sibuk)</span>
            <span>30%</span>
            <span>60% (Minim alarm palsu)</span>
          </div>
        </div>
      </section>

      {/* 4 Kartu metrik dampak operasional */}
      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded border-l-4 border-[#0D6E6E] border-y border-r border-y-[#D8D3C6] border-r-[#D8D3C6] bg-white p-4">
          <div className="text-xs text-[#4C5D6F]">Paket Telat Tertangkap</div>
          <div className="font-mono-num mt-1 text-2xl font-bold text-[#0D6E6E]">
            {stats.tp.toLocaleString('id-ID')}
          </div>
          <div className="font-mono-num mt-1 text-xs text-[#4C5D6F]">
            Recall: <strong className="text-[#0E2439]">{(stats.recall * 100).toFixed(1)}%</strong> dari {data.total_actual_late} telat
          </div>
        </div>

        <div className="rounded border-l-4 border-[#C84B24] border-y border-r border-y-[#D8D3C6] border-r-[#D8D3C6] bg-white p-4">
          <div className="text-xs text-[#4C5D6F]">Paket Telat Lolos</div>
          <div className="font-mono-num mt-1 text-2xl font-bold text-[#C84B24]">
            {stats.fn.toLocaleString('id-ID')}
          </div>
          <div className="mt-1 text-xs text-[#4C5D6F]">
            Tidak terdeteksi sebelum dikirim
          </div>
        </div>

        <div className="rounded border border-[#D8D3C6] bg-white p-4">
          <div className="text-xs text-[#4C5D6F]">Peringatan Palsu (False Alarm)</div>
          <div className="font-mono-num mt-1 text-2xl font-bold text-[#8F5910]">
            {stats.fp.toLocaleString('id-ID')}
          </div>
          <div className="font-mono-num mt-1 text-xs text-[#4C5D6F]">
            Precision: <strong className="text-[#0E2439]">{(stats.precision * 100).toFixed(1)}%</strong> · F1: {(stats.f1 * 100).toFixed(1)}%
          </div>
        </div>

        <div className="rounded border border-[#D8D3C6] bg-white p-4">
          <div className="text-xs text-[#4C5D6F]">Beban Cek Manual Tim</div>
          <div className="font-mono-num mt-1 text-2xl font-bold text-[#0E2439]">
            {stats.workloadPct.toFixed(1)}%
          </div>
          <div className="font-mono-num mt-1 text-xs text-[#4C5D6F]">
            {stats.flagged.toLocaleString('id-ID')} dari {data.total_orders.toLocaleString('id-ID')} order
          </div>
        </div>
      </section>

      {/* Grafik kurva trade-off + Matriks Keputusan 2x2 */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="rounded border border-[#D8D3C6] bg-white p-5 lg:col-span-7">
          <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
            Kurva Trade-Off: Daya Tangkap vs Ketepatan vs Beban Kerja
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Garis putus-putus vertikal menunjukkan posisi batas waspada saat ini ({threshold.toFixed(2)}).
          </p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curveData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#EAE6DC" />
                <XAxis
                  dataKey="threshold"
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
                <ReferenceLine
                  x={Number(threshold.toFixed(2))}
                  stroke="#0E2439"
                  strokeDasharray="4 4"
                  strokeWidth={1.5}
                />
                <Line type="monotone" dataKey="recallPct" name="Daya Tangkap Telat / Recall (%)" stroke="#0D6E6E" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="precisionPct" name="Ketepatan Alarm / Precision (%)" stroke="#C84B24" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="flaggedPct" name="Total Order Dicek Manual (%)" stroke="#0E2439" strokeWidth={1.8} strokeDasharray="5 3" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded border border-[#D8D3C6] bg-white p-5 lg:col-span-5">
          <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
            Matriks Keputusan (Confusion Matrix)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Rincian hasil prediksi pada batas waspada {(threshold * 100).toFixed(0)}%.
          </p>

          <div className="mt-4 grid grid-cols-2 gap-2.5 text-center">
            <div className="rounded border border-[#A8D5D3] bg-[#E9F5F4] p-3.5">
              <div className="text-[11px] font-semibold text-[#0A5757]">Benar Telat &amp; Dicegat (TP)</div>
              <div className="font-mono-num mt-1 text-2xl font-bold text-[#0A5757]">
                {stats.tp.toLocaleString('id-ID')}
              </div>
              <div className="mt-1 text-[11px] text-[#4C5D6F]">Aktual Telat · Ditandai</div>
            </div>

            <div className="rounded border border-[#E9B7A7] bg-[#FDF0EC] p-3.5">
              <div className="text-[11px] font-semibold text-[#A43817]">Telat tapi Lolos (FN)</div>
              <div className="font-mono-num mt-1 text-2xl font-bold text-[#A43817]">
                {stats.fn.toLocaleString('id-ID')}
              </div>
              <div className="mt-1 text-[11px] text-[#4C5D6F]">Aktual Telat · Tidak Ditandai</div>
            </div>

            <div className="rounded border border-[#E6CE97] bg-[#FCF6E8] p-3.5">
              <div className="text-[11px] font-semibold text-[#8F5910]">Alarm Palsu (FP)</div>
              <div className="font-mono-num mt-1 text-2xl font-bold text-[#8F5910]">
                {stats.fp.toLocaleString('id-ID')}
              </div>
              <div className="mt-1 text-[11px] text-[#4C5D6F]">Tepat Waktu · Ikut Dicek</div>
            </div>

            <div className="rounded border border-[#D8D3C6] bg-[#F4F2EC] p-3.5">
              <div className="text-[11px] font-semibold text-[#4C5D6F]">Tepat Waktu &amp; Lancar (TN)</div>
              <div className="font-mono-num mt-1 text-2xl font-bold text-[#0E2439]">
                {stats.tn.toLocaleString('id-ID')}
              </div>
              <div className="mt-1 text-[11px] text-[#4C5D6F]">Tepat Waktu · Langsung Jalan</div>
            </div>
          </div>

          <p className="mt-4 border-t border-[#EAE6DC] pt-3 text-xs leading-relaxed text-[#4C5D6F]">
            Dengan batas <strong className="font-mono-num text-[#0E2439]">{(threshold * 100).toFixed(0)}%</strong>, tim operasional cukup memeriksa{' '}
            <strong className="font-mono-num text-[#0E2439]">{stats.flagged.toLocaleString('id-ID')}</strong> pengiriman ({stats.workloadPct.toFixed(1)}%) untuk mencegah{' '}
            <strong className="font-mono-num text-[#0D6E6E]">{stats.tp.toLocaleString('id-ID')}</strong> keterlambatan sebelum paket dikirim.
          </p>
        </section>
      </div>

      {/* Antrean order paling berisiko */}
      <section className="rounded border border-[#D8D3C6] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#D8D3C6] px-4 py-3">
          <div>
            <h2 className="font-display text-sm font-bold uppercase tracking-wide text-[#0E2439]">
              Daftar Antrean Order Paling Berisiko (60 Teratas di Data Uji)
            </h2>
          </div>
          <label className="flex items-center gap-2 text-xs text-[#4C5D6F]">
            <input
              type="checkbox"
              checked={onlyFlagged}
              onChange={(e) => setOnlyFlagged(e.target.checked)}
              className="accent-[#0E2439]"
            />
            Hanya tampilkan yang melewati batas ({(threshold * 100).toFixed(0)}%)
          </label>
        </div>

        <div className="max-h-80 overflow-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="sticky top-0 bg-[#F4F2EC] text-[11px] uppercase tracking-wider text-[#4C5D6F]">
              <tr>
                <th className="border-b border-[#D8D3C6] px-3 py-2">ID Order</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2">Waktu Disetujui (T0)</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2">Rute</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2 text-right">SLA (hari)</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2 text-right">Jarak (km)</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2 text-right">Prediksi Risiko</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2">Hasil Aktual</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EAE6DC]">
              {queueRows.map((row) => (
                <tr key={row.order_id} className="hover:bg-[#FAF9F5]">
                  <td className="font-mono-num px-3 py-2 text-[#0E2439]">{row.order_id.slice(0, 12)}...</td>
                  <td className="font-mono-num px-3 py-2 text-[#4C5D6F]">{row.order_approved_at}</td>
                  <td className="font-mono-num px-3 py-2 font-medium text-[#0E2439]">
                    {row.seller_state} → {row.customer_state}
                  </td>
                  <td className="font-mono-num px-3 py-2 text-right">{row.promised_days.toFixed(1)}</td>
                  <td className="font-mono-num px-3 py-2 text-right">
                    {row.haversine_distance_km >= 0
                      ? Math.round(row.haversine_distance_km).toLocaleString('id-ID')
                      : '-'}
                  </td>
                  <td className="font-mono-num px-3 py-2 text-right font-semibold text-[#C84B24]">
                    {(row.y_prob * 100).toFixed(1)}%
                  </td>
                  <td className="px-3 py-2">
                    {row.y_true === 1 ? (
                      <span className="rounded-sm border border-[#E9B7A7] bg-[#FDF0EC] px-2 py-0.5 text-[11px] font-semibold text-[#A43817]">
                        TELAT
                      </span>
                    ) : (
                      <span className="rounded-sm border border-[#D8D3C6] bg-[#F4F2EC] px-2 py-0.5 text-[11px] text-[#4C5D6F]">
                        TEPAT WAKTU
                      </span>
                    )}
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
