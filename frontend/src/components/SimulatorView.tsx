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

  // Hitung Confusion Matrix & metrik operasional secara instan di browser untuk seluruh 14.469 order Test Set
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

  // Kurva trade-off Recall, Precision, dan Beban Inspeksi lintas threshold (0.05 - 0.50)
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
      <div className="border-b border-[#D8D3C6] pb-4">
        <p className="font-mono-num text-xs uppercase tracking-wider text-[#4C5D6F]">
          Future Out-of-Time Test Set · {data.total_orders.toLocaleString()} Orders ({data.total_actual_late.toLocaleString()} Late / {data.base_late_rate_pct}%)
        </p>
        <h1 className="font-display mt-1 text-2xl font-bold tracking-tight text-[#0E2439]">
          Operational Threshold & Inspection Workload Simulator
        </h1>
      </div>

      {/* Panel kontrol slider threshold */}
      <section className="rounded border border-[#D8D3C6] bg-white p-5">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="text-xs font-semibold uppercase tracking-wide text-[#4C5D6F]">
              Active Decision Cutoff
            </div>
            <div className="mt-1 flex items-baseline gap-2.5">
              <span className="font-mono-num text-3xl font-semibold text-[#0E2439]">
                {threshold.toFixed(2)}
              </span>
              <span className="text-xs text-[#4C5D6F]">
                Flag order when predicted delay risk &ge; {(threshold * 100).toFixed(0)}%
              </span>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 text-xs">
            {[
              { label: 'High Recall (0.09)', val: 0.09 },
              { label: `Val-Tuned F1 (${data.recommended_threshold.toFixed(2)})`, val: data.recommended_threshold },
              { label: 'Low Workload (0.25)', val: 0.25 },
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
            <span>0.05 (Catch more delays, high inspection load)</span>
            <span>0.30</span>
            <span>0.60 (Minimal false alarms)</span>
          </div>
        </div>
      </section>

      {/* 4 Kartu metrik dampak operasional */}
      <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded border-l-4 border-[#0D6E6E] border-y border-r border-y-[#D8D3C6] border-r-[#D8D3C6] bg-white p-4">
          <div className="text-xs text-[#4C5D6F]">Late Orders Caught (TP)</div>
          <div className="font-mono-num mt-1 text-2xl font-semibold text-[#0D6E6E]">
            {stats.tp.toLocaleString()}
          </div>
          <div className="font-mono-num mt-1 text-xs text-[#4C5D6F]">
            Recall: <strong className="text-[#0E2439]">{(stats.recall * 100).toFixed(1)}%</strong> of {data.total_actual_late}
          </div>
        </div>

        <div className="rounded border-l-4 border-[#C84B24] border-y border-r border-y-[#D8D3C6] border-r-[#D8D3C6] bg-white p-4">
          <div className="text-xs text-[#4C5D6F]">Late Orders Missed (FN)</div>
          <div className="font-mono-num mt-1 text-2xl font-semibold text-[#C84B24]">
            {stats.fn.toLocaleString()}
          </div>
          <div className="font-mono-num mt-1 text-xs text-[#4C5D6F]">
            Unflagged delays reaching customer
          </div>
        </div>

        <div className="rounded border border-[#D8D3C6] bg-white p-4">
          <div className="text-xs text-[#4C5D6F]">False Alarms (FP)</div>
          <div className="font-mono-num mt-1 text-2xl font-semibold text-[#8F5910]">
            {stats.fp.toLocaleString()}
          </div>
          <div className="font-mono-num mt-1 text-xs text-[#4C5D6F]">
            Precision: <strong className="text-[#0E2439]">{(stats.precision * 100).toFixed(1)}%</strong> · F1: {(stats.f1 * 100).toFixed(1)}%
          </div>
        </div>

        <div className="rounded border border-[#D8D3C6] bg-white p-4">
          <div className="text-xs text-[#4C5D6F]">Manual Review Load</div>
          <div className="font-mono-num mt-1 text-2xl font-semibold text-[#0E2439]">
            {stats.workloadPct.toFixed(1)}%
          </div>
          <div className="font-mono-num mt-1 text-xs text-[#4C5D6F]">
            {stats.flagged.toLocaleString()} / {data.total_orders.toLocaleString()} orders flagged
          </div>
        </div>
      </section>

      {/* Grafik kurva trade-off + Confusion Matrix 2x2 */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="rounded border border-[#D8D3C6] bg-white p-5 lg:col-span-7">
          <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
            Recall vs. Precision vs. Inspection Volume
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Vertical marker tracks the active threshold ({threshold.toFixed(2)}) across future Test orders.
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
                    fontFamily: 'JetBrains Mono',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <ReferenceLine
                  x={Number(threshold.toFixed(2))}
                  stroke="#0E2439"
                  strokeDasharray="4 4"
                  strokeWidth={1.5}
                />
                <Line type="monotone" dataKey="recallPct" name="Recall (%)" stroke="#0D6E6E" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="precisionPct" name="Precision (%)" stroke="#C84B24" strokeWidth={2.2} dot={false} />
                <Line type="monotone" dataKey="flaggedPct" name="Flagged Load (%)" stroke="#0E2439" strokeWidth={1.8} strokeDasharray="5 3" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="rounded border border-[#D8D3C6] bg-white p-5 lg:col-span-5">
          <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
            Live Confusion Matrix (Test Set)
          </h2>
          <p className="mt-0.5 text-xs text-[#4C5D6F]">
            Operational outcome counts at cutoff {threshold.toFixed(2)}.
          </p>

          <div className="mt-4 grid grid-cols-2 gap-2.5 text-center">
            <div className="rounded border border-[#A8D5D3] bg-[#E9F5F4] p-4">
              <div className="font-mono-num text-[11px] uppercase text-[#0A5757]">True Positive (Caught)</div>
              <div className="font-mono-num mt-1 text-2xl font-bold text-[#0A5757]">
                {stats.tp.toLocaleString()}
              </div>
              <div className="mt-1 text-[11px] text-[#4C5D6F]">Actual Late · Flagged</div>
            </div>

            <div className="rounded border border-[#E9B7A7] bg-[#FDF0EC] p-4">
              <div className="font-mono-num text-[11px] uppercase text-[#A43817]">False Negative (Missed)</div>
              <div className="font-mono-num mt-1 text-2xl font-bold text-[#A43817]">
                {stats.fn.toLocaleString()}
              </div>
              <div className="mt-1 text-[11px] text-[#4C5D6F]">Actual Late · Cleared</div>
            </div>

            <div className="rounded border border-[#E6CE97] bg-[#FCF6E8] p-4">
              <div className="font-mono-num text-[11px] uppercase text-[#8F5910]">False Positive (Extra Check)</div>
              <div className="font-mono-num mt-1 text-2xl font-bold text-[#8F5910]">
                {stats.fp.toLocaleString()}
              </div>
              <div className="mt-1 text-[11px] text-[#4C5D6F]">Actual On-Time · Flagged</div>
            </div>

            <div className="rounded border border-[#D8D3C6] bg-[#F4F2EC] p-4">
              <div className="font-mono-num text-[11px] uppercase text-[#4C5D6F]">True Negative (Smooth)</div>
              <div className="font-mono-num mt-1 text-2xl font-bold text-[#0E2439]">
                {stats.tn.toLocaleString()}
              </div>
              <div className="mt-1 text-[11px] text-[#4C5D6F]">Actual On-Time · Cleared</div>
            </div>
          </div>

          <p className="mt-4 border-t border-[#EAE6DC] pt-3 text-xs leading-relaxed text-[#4C5D6F]">
            At <strong className="font-mono-num text-[#0E2439]">{threshold.toFixed(2)}</strong>, operations inspects{' '}
            <strong className="font-mono-num text-[#0E2439]">{stats.flagged.toLocaleString()}</strong> shipments ({stats.workloadPct.toFixed(1)}%) to intercept{' '}
            <strong className="font-mono-num text-[#0D6E6E]">{stats.tp.toLocaleString()}</strong> late deliveries before dispatch.
          </p>
        </section>
      </div>

      {/* Tabel antrean order paling berisiko */}
      <section className="rounded border border-[#D8D3C6] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#D8D3C6] px-4 py-3">
          <div>
            <h2 className="font-display text-sm font-semibold uppercase tracking-wide text-[#0E2439]">
              Highest-Risk Future Test Queue (Preview Top 60)
            </h2>
          </div>
          <label className="flex items-center gap-2 text-xs text-[#4C5D6F]">
            <input
              type="checkbox"
              checked={onlyFlagged}
              onChange={(e) => setOnlyFlagged(e.target.checked)}
              className="accent-[#0E2439]"
            />
            Show only flagged (&ge; {(threshold * 100).toFixed(0)}%)
          </label>
        </div>

        <div className="max-h-80 overflow-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="sticky top-0 bg-[#F4F2EC] text-[11px] uppercase tracking-wider text-[#4C5D6F]">
              <tr>
                <th className="border-b border-[#D8D3C6] px-3 py-2">Order ID</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2">Approved At (T0)</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2">Route</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2 text-right">SLA (d)</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2 text-right">Dist (km)</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2 text-right">Pred Risk</th>
                <th className="border-b border-[#D8D3C6] px-3 py-2">Actual Outcome</th>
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
                    {row.haversine_distance_km >= 0 ? Math.round(row.haversine_distance_km).toLocaleString() : '-'}
                  </td>
                  <td className="font-mono-num px-3 py-2 text-right font-semibold text-[#C84B24]">
                    {(row.y_prob * 100).toFixed(1)}%
                  </td>
                  <td className="px-3 py-2">
                    {row.y_true === 1 ? (
                      <span className="rounded-sm border border-[#E9B7A7] bg-[#FDF0EC] px-2 py-0.5 font-mono-num text-[11px] font-semibold text-[#A43817]">
                        LATE
                      </span>
                    ) : (
                      <span className="rounded-sm border border-[#D8D3C6] bg-[#F4F2EC] px-2 py-0.5 font-mono-num text-[11px] text-[#4C5D6F]">
                        ON-TIME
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
