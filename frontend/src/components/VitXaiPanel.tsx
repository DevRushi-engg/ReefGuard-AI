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
      className="mt-5 space-y-3 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5 print:break-inside-avoid"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="flex items-center gap-1.5 text-xs font-semibold text-[var(--rg-text,#172D3B)]">
          <Eye className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
          ViT Classifier Visual Explainability (XAI)
        </h4>
        <span className="rounded-full bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-0.5 font-mono text-xs font-medium text-[var(--rg-primary-ink,#066D70)]">
          Target: {xai.targetClass} · {gridLabel} patch grid
        </span>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <figure className="overflow-hidden rounded-lg bg-[var(--rg-panel,#FFFFFF)] p-2">
          <AuthorizedImage
            src={cropUrl}
            alt="Original cropped hard-coral ROI passed to ViT"
            className="max-h-48 w-full object-contain"
          />
          <figcaption className="mt-1.5 text-center text-xs text-[var(--rg-secondary,#526879)]">
            Analyzed ROI Crop
          </figcaption>
        </figure>
        <figure className="overflow-hidden rounded-lg bg-[var(--rg-panel,#FFFFFF)] p-2">
          <AuthorizedImage
            src={xai.heatmapUrl}
            alt={`ViT gradient-weighted attention rollout heatmap for target ${xai.targetClass}`}
            className="max-h-48 w-full object-contain"
          />
          <figcaption className="mt-1.5 text-center text-xs text-[var(--rg-secondary,#526879)]">
            Attention Rollout Overlay ({xai.targetClass})
          </figcaption>
        </figure>
      </div>

      <dl className="grid grid-cols-2 gap-2.5 rounded-lg bg-[var(--rg-panel,#FFFFFF)] p-3 text-xs tabular-nums sm:grid-cols-4">
        <div>
          <dt className="text-[var(--rg-secondary,#526879)]">Method</dt>
          <dd className="truncate font-mono text-[var(--rg-text,#172D3B)]" title={xai.method}>
            Grad-Attn Rollout
          </dd>
        </div>
        <div>
          <dt className="text-[var(--rg-secondary,#526879)]">Target Score</dt>
          <dd className="font-mono text-[var(--rg-text,#172D3B)]">
            {typeof xai.targetScore === 'number' ? xai.targetScore.toFixed(4) : '—'}
          </dd>
        </div>
        <div>
          <dt className="text-[var(--rg-secondary,#526879)]">Peak Patch (r, c)</dt>
          <dd className="font-mono text-[var(--rg-text,#172D3B)]">
            {xai.peakPatch ? `(${xai.peakPatch.row}, ${xai.peakPatch.col})` : '—'}
          </dd>
        </div>
        <div>
          <dt className="text-[var(--rg-secondary,#526879)]">Latency</dt>
          <dd className="font-mono text-[var(--rg-text,#172D3B)]">
            {typeof xai.elapsedMs === 'number' ? `${xai.elapsedMs.toFixed(0)} ms` : '—'}
          </dd>
        </div>
      </dl>

      <div className="flex items-start gap-2 rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-2.5 text-xs text-[var(--rg-attention,#A65B13)]">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span className="max-w-[72ch]">{xai.disclaimer}</span>
      </div>
    </section>
  );
}
