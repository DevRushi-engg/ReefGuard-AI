import { AlertTriangle, FlaskConical, Lock, ShieldAlert } from 'lucide-react';
import { BleachingRiskShapPanel } from '../components/BleachingRiskShapPanel';
import { useAppContext } from '../context/AppContext';

export function ResearchPage() {
  const { capabilities } = useAppContext();
  const xgbCap = capabilities.bleaching_risk_xgboost;
  const detCap = capabilities.coral_detection;
  const copCap = capabilities.copernicus_marine;
  const xgbEnabled = xgbCap?.status === 'experimental';

  return (
    <div className="space-y-6">
      <div>
        <div className="flex flex-wrap items-center gap-2">
          <FlaskConical className="h-6 w-6 text-[#087F83]" aria-hidden="true" />
          <h1 className="text-2xl font-semibold text-[#172D3B]">
            Research Evaluation &amp; Gated Modules
          </h1>
        </div>
        <p className="mt-1 text-sm text-[#526879]">
          Reproducible v0.3 experimental evaluations, feasibility gate disclosures, and blocked
          external integrations kept separate from live Indian survey and station workflows.
        </p>
      </div>

      {/* Research-Only XGBoost + TreeExplainer SHAP */}
      {xgbEnabled ? (
        <BleachingRiskShapPanel enabled={true} />
      ) : (
        <section className="rounded-xl border border-[#DCE5EB] bg-white p-5">
          <div className="flex items-start gap-2.5 text-sm text-[#526879]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#A65B13]" aria-hidden="true" />
            <div>
              <h2 className="font-semibold text-[#172D3B]">
                XGBoost Bleaching Model + TreeExplainer SHAP ({xgbCap?.status ?? 'unavailable'})
              </h2>
              <p className="mt-1 text-xs">
                {xgbCap?.disclaimer ??
                  'Research evaluation artifacts are currently disabled or unavailable on disk.'}
              </p>
            </div>
          </div>
        </section>
      )}

      {/* Gated / Blocked Disclosures */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="min-w-0 space-y-3 rounded-xl border border-[#DCE5EB] bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#172D3B]">
              <ShieldAlert className="h-4 w-4 shrink-0 text-[#A65B13]" aria-hidden="true" />
              YOLO11 Coral Region Detection
            </h2>
            <span className="rounded-full border border-amber-300 bg-[#FDF6EC] px-2.5 py-0.5 text-[11px] font-semibold text-[#A65B13]">
              {detCap?.status ?? 'disabled'} · Not Live Integrated
            </span>
          </div>
          <p className="break-words text-xs leading-relaxed text-[#526879]">
            Evaluated <code className="break-all">LibreYOLO/coral-lwptl</code> (collapsed 14 growth forms into{' '}
            <code>hard_coral</code>) with strict sequence-cluster-disjoint splits using bounded
            CPU <code>YOLO11n</code> transfer learning (exported to ONNX). Held-out test metrics:{' '}
            <strong className="font-mono text-[#172D3B]">
              mAP50 = 0.3914, mAP50-95 = 0.2482, Recall = 0.3879, Precision = 0.5097
            </strong>{' '}
            (below the 0.45 mAP50 / 0.45 recall gate).
          </p>
          <p className="break-words text-xs leading-relaxed text-[#526879]">
            Per the engineering gate policy, <code className="break-all">enable_coral_detection</code> remains{' '}
            <code>false</code> (<code>503 DETECTION_UNAVAILABLE</code>), zero dead detection
            buttons appear in the live survey editor, and generic COCO YOLO weights are strictly
            prohibited.
          </p>
        </section>

        <section className="min-w-0 space-y-3 rounded-xl border border-[#DCE5EB] bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#172D3B]">
              <Lock className="h-4 w-4 shrink-0 text-[#AD3737]" aria-hidden="true" />
              Copernicus Marine Service Integration
            </h2>
            <span className="rounded-full border border-red-200 bg-[#FDF2F2] px-2.5 py-0.5 text-[11px] font-semibold text-[#AD3737]">
              {copCap?.status ?? 'blocked'} ({copCap?.errorCode ?? 'CREDENTIALS_REQUIRED'})
            </span>
          </div>
          <p className="break-words text-xs leading-relaxed text-[#526879]">
            Target product: <code className="break-all">GLOBAL_ANALYSISFORECAST_PHY_001_024</code> (
            <code className="break-all">cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m</code>, 1/12° horizontal resolution,
            ocean currents <code>uo</code>/<code>vo</code>, potential temperature{' '}
            <code>thetao</code>, salinity <code>so</code>) under Copernicus Marine Service License.
          </p>
          <p className="break-words text-xs leading-relaxed text-[#526879]">
            Public STAC metadata is reachable (HTTP 200) and <code>copernicusmarine==2.5.2</code>{' '}
            passes pip dry-run against <code>numpy==2.4.6</code>, but subset/data downloads require
            registered account credentials (<code className="break-all">COPERNICUSMARINE_SERVICE_USERNAME</code> /{' '}
            <code>PASSWORD</code>). No credentials or synthetic ocean current fields are bundled.
          </p>
        </section>
      </div>
    </div>
  );
}
