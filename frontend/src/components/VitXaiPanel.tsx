import { Eye, Info } from 'lucide-react';
import type { VitXaiMetadata } from '../types/api';
import { AuthorizedImage } from './AuthorizedImage';

interface VitXaiPanelProps {
  xai: VitXaiMetadata;
  cropUrl: string;
}

export function VitXaiPanel({ xai, cropUrl }: VitXaiPanelProps) {
  const gridLabel = Array.isArray(xai.gridSize) ? `${xai.gridSize[0]}×${xai.gridSize[1]}` : '14×14';

  return (
    <section
      aria-label="ViT visual explainability attribution"
      className="mt-5 space-y-3 rounded-lg border border-[#DCE5EB] bg-[#F4F7FA] p-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="flex items-center gap-1.5 text-xs font-semibold text-[#172D3B]">
          <Eye className="h-3.5 w-3.5 text-[#087F83]" aria-hidden="true" />
          ViT Classifier Visual Explainability (XAI)
        </h4>
        <span className="rounded-full border border-teal-200 bg-white px-2 py-0.5 font-mono text-[11px] text-[#087F83]">
          Target: {xai.targetClass} · {gridLabel} patch grid
        </span>
      </div>

      <div className="grid gap-2 sm:grid-cols-2">
        <figure className="overflow-hidden rounded border border-[#DCE5EB] bg-white p-1.5">
          <AuthorizedImage
            src={cropUrl}
            alt="Original cropped hard-coral ROI passed to ViT"
            className="max-h-48 w-full object-contain"
          />
          <figcaption className="mt-1 text-center text-[11px] text-[#526879]">
            Analyzed ROI Crop
          </figcaption>
        </figure>
        <figure className="overflow-hidden rounded border border-[#DCE5EB] bg-white p-1.5">
          <AuthorizedImage
            src={xai.heatmapUrl}
            alt={`ViT gradient-weighted attention rollout heatmap for target ${xai.targetClass}`}
            className="max-h-48 w-full object-contain"
          />
          <figcaption className="mt-1 text-center text-[11px] text-[#526879]">
            Attention Rollout Overlay ({xai.targetClass})
          </figcaption>
        </figure>
      </div>

      <dl className="grid grid-cols-2 gap-2 rounded border border-[#DCE5EB] bg-white p-2.5 text-[11px] tabular-nums sm:grid-cols-4">
        <div>
          <dt className="text-[#526879]">Method</dt>
          <dd className="truncate font-mono text-[#172D3B]" title={xai.method}>
            Grad-Attn Rollout
          </dd>
        </div>
        <div>
          <dt className="text-[#526879]">Target Score</dt>
          <dd className="font-mono text-[#172D3B]">
            {typeof xai.targetScore === 'number' ? xai.targetScore.toFixed(4) : '—'}
          </dd>
        </div>
        <div>
          <dt className="text-[#526879]">Peak Patch (r, c)</dt>
          <dd className="font-mono text-[#172D3B]">
            {xai.peakPatch ? `(${xai.peakPatch.row}, ${xai.peakPatch.col})` : '—'}
          </dd>
        </div>
        <div>
          <dt className="text-[#526879]">Latency</dt>
          <dd className="font-mono text-[#172D3B]">
            {typeof xai.elapsedMs === 'number' ? `${xai.elapsedMs.toFixed(0)} ms` : '—'}
          </dd>
        </div>
      </dl>

      <div className="flex items-start gap-1.5 rounded border border-amber-200 bg-[#FDF6EC] p-2.5 text-[11px] text-[#A65B13]">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span>{xai.disclaimer}</span>
      </div>
    </section>
  );
}
