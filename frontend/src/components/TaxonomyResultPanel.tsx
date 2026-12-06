import { useState } from 'react';
import { AlertTriangle, Layers } from 'lucide-react';
import {
  classifyUploadTaxonomy,
  type TaxonomyResponse,
} from '../lib/v03_detection_taxonomy';
import type { RoiBox } from '../types/api';

interface TaxonomyResultPanelProps {
  uploadId?: string;
  enabled: boolean;
  roi?: RoiBox;
  hardCoralConfirmed?: boolean;
  preprocessId?: string | null;
  result: TaxonomyResponse | null;
  onResultChange?: (next: TaxonomyResponse | null) => void;
  readOnly?: boolean;
}

export function TaxonomyResultPanel({
  uploadId,
  enabled,
  roi,
  hardCoralConfirmed = false,
  preprocessId = null,
  result,
  onResultChange,
  readOnly = false,
}: TaxonomyResultPanelProps) {
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!enabled && !result) {
    return null;
  }

  const handleRunTaxonomy = async () => {
    if (!uploadId || !roi) return;
    if (!hardCoralConfirmed) {
      setErrorMsg(
        'Confirm that the selected ROI contains hard coral before running taxonomy classification.',
      );
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await classifyUploadTaxonomy(uploadId, {
        roi,
        hardCoralConfirmed,
        preprocessId,
      });
      onResultChange?.(resp);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Taxonomy classification failed.',
      );
    } finally {
      setBusy(false);
    }
  };

  const sortedScores = result
    ? Object.entries(result.scores).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <section
      aria-label="Coral morphology and taxonomy classification"
      className="rounded-xl border border-[#DCE5EB] bg-white p-4 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers className="h-4 w-4 text-[#087F83]" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-[#172D3B]">
            Coral Growth-Form / Morphology (Experimental)
          </h3>
        </div>

        {!readOnly && uploadId && roi && (
          <button
            type="button"
            disabled={busy || !hardCoralConfirmed}
            onClick={handleRunTaxonomy}
            className="rounded-md bg-[#102D43] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#173E5C] disabled:opacity-50"
          >
            {busy ? 'Classifying…' : 'Classify Confirmed ROI Morphology'}
          </button>
        )}
      </div>

      {!readOnly && !hardCoralConfirmed && (
        <p className="mt-2 text-xs text-[#526879]">
          Requires confirmed hard-coral ROI before morphology classification can run.
        </p>
      )}

      {errorMsg && (
        <p role="alert" className="mt-2 text-xs font-medium text-[#AD3737]">
          {errorMsg}
        </p>
      )}

      {result && (
        <div className="mt-3 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#DCE5EB] bg-[#F4F7FA] p-3">
            <div>
              <p className="text-xs uppercase tracking-wide text-[#526879]">
                {result.level} prediction
              </p>
              <p className="text-base font-semibold text-[#172D3B]">
                {result.displayLabel}
              </p>
            </div>
            <div className="text-right tabular-nums">
              <p className="font-mono text-sm font-semibold text-[#172D3B]">
                {(result.confidence * 100).toFixed(1)}%
              </p>
              <p className="text-[11px] text-[#526879]">
                threshold {(result.threshold * 100).toFixed(0)}% ·{' '}
                {result.elapsedMs.toFixed(0)} ms
              </p>
            </div>
          </div>

          {result.reviewRequired && (
            <div className="flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 p-2.5 text-xs text-amber-900">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>
                Confidence below threshold — marked{' '}
                <strong>Unresolved / low confidence</strong>. Manual expert review recommended.
              </span>
            </div>
          )}

          <div className="space-y-1.5">
            {sortedScores.map(([cls, score]) => (
              <div key={cls} className="space-y-0.5">
                <div className="flex justify-between text-xs text-[#172D3B]">
                  <span className="font-mono">{cls}</span>
                  <span className="tabular-nums font-mono">
                    {(score * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#DCE5EB]">
                  <div
                    className="h-full rounded-full bg-[#087F83]"
                    style={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <p className="text-[11px] text-[#526879]">
            Independent experimental {result.level} classifier ({result.modelId}); never overrides M1 coral bleaching health status and makes no species-level claims.
          </p>
        </div>
      )}
    </section>
  );
}
