import { useEffect, useState } from 'react';
import { Activity, Compass, SlidersHorizontal } from 'lucide-react';
import { fetchDiagnostics, fetchMetadata, fetchSimulatorData } from './api';
import DiagnosticsView from './components/DiagnosticsView';
import PredictView from './components/PredictView';
import SimulatorView from './components/SimulatorView';
import type { DiagnosticsResponse, MetadataResponse, SimulatorResponse } from './types';

type ActiveTab = 'predict' | 'simulator' | 'diagnostics';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('predict');
  const [metadata, setMetadata] = useState<MetadataResponse | null>(null);
  const [simulatorData, setSimulatorData] = useState<SimulatorResponse | null>(null);
  const [diagnosticsData, setDiagnosticsData] = useState<DiagnosticsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Muat metadata form, data simulator Test Set, dan artefak diagnostik saat halaman pertama dibuka
  useEffect(() => {
    let active = true;
    Promise.all([fetchMetadata(), fetchSimulatorData(), fetchDiagnostics()])
      .then(([meta, sim, diag]) => {
        if (!active) return;
        setMetadata(meta);
        setSimulatorData(sim);
        setDiagnosticsData(diag);
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const navItems: Array<{ id: ActiveTab; label: string; hint: string; icon: typeof Compass }> = [
    { id: 'predict', label: 'Prediksi & Alasan', hint: 'Cek 1 order atau CSV', icon: Compass },
    { id: 'simulator', label: 'Simulator Batas Risiko', hint: 'Atur sensitivitas alarm', icon: SlidersHorizontal },
    { id: 'diagnostics', label: 'Evaluasi & Audit Data', hint: 'Performa & anti-leakage', icon: Activity },
  ];

  return (
    <div className="min-h-screen bg-[#F4F2EC] text-[#111E2B]">
      {/* Header navigasi utama bergaya konsol operasi logistik */}
      <header className="border-b border-[#0A1A29] bg-[#0E2439] text-white">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-4 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-3.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-sm bg-[#C84B24] font-mono-num text-sm font-bold tracking-tight text-white">
              IQ
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-display text-lg font-bold tracking-tight">DeliverIQ</span>
                <span className="rounded-sm border border-white/20 bg-white/10 px-2 py-0.5 font-mono-num text-[10px] uppercase tracking-wider text-slate-200">
                  LightGBM · Titik T0
                </span>
              </div>
              <p className="text-xs text-slate-300">
                Sistem Deteksi Dini Risiko Keterlambatan Pengiriman Sebelum Paket Dikirim
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1.5" aria-label="Navigasi utama">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  title={item.hint}
                  className={`inline-flex items-center gap-2 rounded-sm px-3.5 py-2 text-xs font-medium transition ${
                    isActive
                      ? 'bg-[#C84B24] text-white'
                      : 'text-slate-200 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {loading && (
          <div className="rounded border border-[#D8D3C6] bg-white p-10 text-center text-sm text-[#4C5D6F]">
            Memuat model prediksi DeliverIQ dan data evaluasi...
          </div>
        )}

        {error && (
          <div className="rounded border border-[#E9B7A7] bg-[#FDF0EC] p-5 text-sm text-[#A43817]">
            <strong>Gagal terhubung ke server API:</strong> {error}. Pastikan server backend FastAPI sudah berjalan dengan perintah{' '}
            <code className="font-mono-num">uvicorn api.index:app --port 8000</code>.
          </div>
        )}

        {!loading && !error && metadata && simulatorData && diagnosticsData && (
          <>
            {activeTab === 'predict' && <PredictView metadata={metadata} />}
            {activeTab === 'simulator' && <SimulatorView data={simulatorData} />}
            {activeTab === 'diagnostics' && <DiagnosticsView data={diagnosticsData} />}
          </>
        )}
      </main>

      <footer className="mt-12 border-t border-[#D8D3C6] bg-[#EAE6DC]/70">
        <div className="mx-auto flex max-w-7xl flex-col gap-1 px-4 py-4 text-xs text-[#4C5D6F] sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <span>
            DeliverIQ · Dilatih pada 96.456 pengiriman Olist dengan pemisahan waktu kronologis (bebas bocor data)
          </span>
          <span className="font-mono-num text-[11px]">
            FastAPI Python ML API + Konsol Web React/TypeScript
          </span>
        </div>
      </footer>
    </div>
  );
}
