import { AlertTriangle, FlaskConical, Lock, ShieldAlert } from 'lucide-react';
import { BleachingRiskShapPanel } from '../components/BleachingRiskShapPanel';
import { NoaaBleachingRiskPanel } from '../components/NoaaBleachingRiskPanel';
import { useAppContext } from '../context/AppContext';

export function ResearchPage() {
  const { capabilities } = useAppContext();
  const noaaXgbCap = capabilities.bleaching_risk_noaa;
  const xgbCap = capabilities.bleaching_risk_xgboost;
  const detCap = capabilities.coral_detection;
  const copCap = capabilities.copernicus_marine;
  const noaaXgbEnabled = noaaXgbCap?.status === 'ready';
  const xgbEnabled = xgbCap?.status === 'experimental';
  const detLive = Boolean(detCap?.liveIntegrated);

  return (
    <div className="space-y-6">
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <FlaskConical className="h-6 w-6 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
          <h1 className="text-balance text-2xl font-semibold text-[var(--rg-text,#172D3B)]">
            Research Evaluation &amp; Gated Modules
          </h1>
        </div>
        <p className="mt-1 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
          Operational NOAA CRW v3.1 gridded bleaching risk assessment alongside reproducible v0.3
          experimental evaluations, feasibility gate disclosures, and blocked external integrations.
        </p>
      </div>

      {/* Operational NOAA CRW v3.1 XGBoost + TreeExplainer SHAP */}
      {noaaXgbEnabled ? (
        <NoaaBleachingRiskPanel enabled={true} />
      ) : (
        <section className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          <div className="flex items-start gap-2.5 text-sm text-[var(--rg-secondary,#526879)]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
            <div>
              <h2 className="text-balance font-semibold text-[var(--rg-text,#172D3B)]">
                Operational NOAA CRW v3.1 Bleaching Risk ({noaaXgbCap?.status ?? 'unavailable'})
              </h2>
              <p className="mt-1 max-w-[72ch] text-xs">
                {noaaXgbCap?.disclaimer ??
                  'Operational NOAA CRW v3.1 XGBoost + SHAP artifacts are currently disabled or unavailable.'}
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Preserved Research-Only CoRTAD XGBoost + TreeExplainer SHAP */}
      {xgbEnabled ? (
        <BleachingRiskShapPanel enabled={true} />
      ) : (
        <section className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          <div className="flex items-start gap-2.5 text-sm text-[var(--rg-secondary,#526879)]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
            <div>
              <h2 className="text-balance font-semibold text-[var(--rg-text,#172D3B)]">
                XGBoost Bleaching Model + TreeExplainer SHAP ({xgbCap?.status ?? 'unavailable'})
              </h2>
              <p className="mt-1 max-w-[72ch] text-xs">
                {xgbCap?.disclaimer ??
                  'Research evaluation artifacts are currently disabled or unavailable on disk.'}
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Gated / Blocked Disclosures */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="min-w-0 space-y-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
              <ShieldAlert className="h-4 w-4 shrink-0 text-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
              YOLO11 Coral Region Detection
            </h2>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                detLive
                  ? 'bg-[var(--rg-surface-muted,#EDF2F6)] text-[var(--rg-primary-ink,#066D70)]'
                  : 'bg-[var(--rg-attention-bg,#FDF6EC)] text-[var(--rg-attention,#A65B13)]'
              }`}
            >
              {detCap?.status ?? 'disabled'} · {detLive ? 'Live Integrated' : 'Not Live Integrated'}
            </span>
          </div>
          <p className="max-w-[72ch] break-words text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
            Evaluated <code className="break-all">LibreYOLO/coral-lwptl</code> (collapsed 14 growth forms into{' '}
            <code>hard_coral</code>) with strict sequence-cluster-disjoint splits using bounded
            CPU <code>YOLO11n</code> transfer learning (exported to ONNX). Held-out test metrics:{' '}
            <strong className="font-mono text-[var(--rg-text,#172D3B)]">
              mAP50 = 0.3914, mAP50-95 = 0.2482, Recall = 0.3879, Precision = 0.5097
            </strong>{' '}
            (below the 0.45 mAP50 / 0.45 recall gate).
          </p>
          <p className="max-w-[72ch] break-words text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
            {detLive ? (
              <>
                <code className="break-all">enable_coral_detection</code> is enabled and passed the
                held-out gate ({detCap?.disclaimer ?? 'Custom-trained hard_coral ONNX detector ready.'}){' '}
                Generic COCO YOLO weights remain strictly prohibited.
              </>
            ) : detCap?.enabled ? (
              <>
                <code className="break-all">enable_coral_detection</code> is enabled in configuration
                (status: <code>{detCap.status}</code>
                {detCap.errorCode ? `, ${detCap.errorCode}` : ''}), but{' '}
                <code>liveIntegrated</code> remains <code>false</code> until a gate-passed{' '}
                <code>hard_coral</code> ONNX model is ready. Generic COCO YOLO weights are strictly
                prohibited.
              </>
            ) : (
              <>
                Per the engineering gate policy,{' '}
                <code className="break-all">enable_coral_detection</code> remains{' '}
                <code>false</code> (<code>503 DETECTION_UNAVAILABLE</code>), zero dead detection
                buttons appear in the live survey editor, and generic COCO YOLO weights are strictly
                prohibited.
              </>
            )}
          </p>
        </section>

        <section className="min-w-0 space-y-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
              <Lock
                className={`h-4 w-4 shrink-0 ${
                  copCap?.status === 'ready'
                    ? 'text-[var(--rg-primary,#087F83)]'
                    : 'text-[var(--rg-alert,#AD3737)]'
                }`}
                aria-hidden="true"
              />
              Copernicus Marine Service Integration
            </h2>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${
                copCap?.status === 'ready'
                  ? 'bg-[var(--rg-surface-muted,#EDF2F6)] text-[var(--rg-primary-ink,#066D70)]'
                  : 'bg-[var(--rg-alert-bg,#FDF2F2)] text-[var(--rg-alert,#AD3737)]'
              }`}
            >
              {copCap?.status ?? 'blocked'}
              {copCap?.errorCode ? ` (${copCap.errorCode})` : ''}
            </span>
          </div>
          <p className="max-w-[72ch] break-words text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
            Product: <code className="break-all">GLOBAL_ANALYSISFORECAST_PHY_001_024</code> using
            per-variable datasets{' '}
            <code className="break-all">cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m</code> (
            <code>uo</code>/<code>vo</code>),{' '}
            <code className="break-all">cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m</code> (
            <code>thetao</code>), and{' '}
            <code className="break-all">cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m</code> (
            <code>so</code>) under Copernicus Marine Service License.
          </p>
          <p className="max-w-[72ch] break-words text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
            {copCap?.status === 'ready'
              ? 'Verified Copernicus Marine Toolbox access and cached NetCDF/xarray subsets are active on the Climate Monitor page. Coarse 1/12° (~9 km) grid resolution does not resolve reef-scale micro-currents; land-masked cells are preserved as null.'
              : 'Requires registered account credentials (COPERNICUSMARINE_SERVICE_USERNAME / PASSWORD) and verified subset retrieval before reporting ready. Coarse 1/12° (~9 km) grid cells are kept separate from NOAA CRW 5 km virtual stations; no synthetic ocean current fields are bundled.'}
          </p>
        </section>
      </div>
    </div>
  );
}
