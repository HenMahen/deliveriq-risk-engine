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

  // Muat metadata, data simulator Test Set, dan artefak diagnostik secara paralel saat aplikasi dibuka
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

  const navItems: Array<{ id: ActiveTab; label: string; icon: typeof Compass }> = [
    { id: 'predict', label: 'Risk Prediction & SHAP', icon: Compass },
    { id: 'simulator', label: 'Threshold Simulator', icon: SlidersHorizontal },
    { id: 'diagnostics', label: 'Diagnostics & Leakage Audit', icon: Activity },
  ];

  return (
    <div className="min-h-screen bg-[#F4F2EC] text-[#111E2B]">
      {/* Header operasi maritim / logistik dengan navigasi 3 halaman fokus AI */}
      <header className="border-b border-[#0A1A29] bg-[#0E2439] text-white">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-3.5 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-sm bg-[#C84B24] font-mono-num text-sm font-bold text-white">
              IQ
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <span className="font-display text-lg font-bold tracking-tight">DeliverIQ</span>
                <span className="rounded-sm border border-white/20 bg-white/10 px-1.5 py-0.5 font-mono-num text-[10px] uppercase tracking-wider text-slate-200">
                  Phase 2 · LightGBM
                </span>
              </div>
              <p className="text-[11px] text-slate-300">
                Pre-Dispatch Delivery Delay Risk Engine · Strict T0 Anti-Leakage Architecture
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1" aria-label="Main navigation">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-sm px-3 py-1.5 text-xs font-medium transition ${
                    isActive
                      ? 'bg-[#C84B24] text-white'
                      : 'text-slate-300 hover:bg-white/10 hover:text-white'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {loading && (
          <div className="rounded border border-[#D8D3C6] bg-white p-8 text-center text-sm text-[#4C5D6F]">
            Loading DeliverIQ model artifacts and evaluation diagnostics...
          </div>
        )}

        {error && (
          <div className="rounded border border-[#E9B7A7] bg-[#FDF0EC] p-5 text-sm text-[#A43817]">
            <strong>Backend Connection Error:</strong> {error}. Make sure the FastAPI server is running on{' '}
            <code className="font-mono-num">uvicorn api.main:app --reload</code>.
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

      <footer className="mt-10 border-t border-[#D8D3C6] bg-[#EAE6DC]/60">
        <div className="mx-auto flex max-w-7xl flex-col gap-1 px-4 py-4 text-[11px] text-[#4C5D6F] sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <span>
            DeliverIQ Risk Engine · Trained on Olist Brazilian E-Commerce (96,456 delivered orders · Chronological Split)
          </span>
          <span className="font-mono-num">
            FastAPI Inference API + React/TypeScript Operations Console
          </span>
        </div>
      </footer>
    </div>
  );
}
