import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  FileDown,
  Info,
  Layers,
  Loader2,
  ShieldCheck,
  SlidersHorizontal,
  ScanSearch,
} from 'lucide-react';
import { ApiError, downloadSurveyReportPdf } from '../lib/api';
import { formatNumber, formatUtcTimestamp } from '../lib/noaa';
import type { SemanticClassStat, SurveyRecord } from '../types/api';
import { AuthorizedImage } from './AuthorizedImage';
import { ErrorAlert } from './ErrorAlert';
import {
  AlertCodeBadge,
  ClassificationBadge,
  ClimateStatusBadge,
  SurveyStatusBadge,
} from './StatusBadge';
import { TaxonomyResultPanel } from './TaxonomyResultPanel';
import { VitXaiPanel } from './VitXaiPanel';

export function SurveyResultView({
  survey,
  showPermalink = true,
}: {
  survey: SurveyRecord;
  showPermalink?: boolean;
}) {
  const health = survey.health;
  const climate = survey.climate;
  const scoresEntries = health?.scores ? Object.entries(health.scores) : [];

  const [exportingPdf, setExportingPdf] = useState(false);
  const [pdfError, setPdfError] = useState<ApiError | Error | null>(null);
  const [showSegOverlay, setShowSegOverlay] = useState(true);
  const [segOpacity, setSegOpacity] = useState(75);
  const pdfAbortRef = useRef<AbortController | null>(null);

  const handleExportPdf = async () => {
    if (exportingPdf) return;
    pdfAbortRef.current?.abort();
    const controller = new AbortController();
    pdfAbortRef.current = controller;

    setExportingPdf(true);
    setPdfError(null);
    try {
      await downloadSurveyReportPdf(survey.id, controller.signal);
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      setPdfError(err instanceof Error ? err : new Error('PDF report export failed.'));
    } finally {
      if (!controller.signal.aborted) setExportingPdf(false);
    }
  };

  type Sam2MetaShape = {
    segmentationId?: string;
    method?: string;
    modelId?: string;
    revision?: string;
    overlayUrl?: string;
    maskUrl?: string;
    visibleSelectedFraction?: number;
    hardCoralPixelCount?: number;
    predictedIou?: number | null;
    elapsedMs?: number;
    prompt?: {
      points?: Array<{ x: number; y: number; label: number }>;
      box?: { x: number; y: number; w: number; h: number } | null;
      preprocessId?: string | null;
    };
  };

  const seg = survey.segmentation as
    | (Sam2MetaShape & {
        allowlistVersion?: string;
        visibleHardCoralFraction?: number;
        classCounts?: SemanticClassStat[];
        sam2Prompt?: Sam2MetaShape;
      })
    | null
    | undefined;

  const det = survey.detection as
    | {
        detectionId?: string;
        modelId?: string;
        revision?: string;
        confidenceThreshold?: number;
        selectedBoxId?: string | null;
        overlayUrl?: string;
        elapsedMs?: number;
        boxes?: Array<{
          id: string;
          x: number;
          y: number;
          w: number;
          h: number;
          confidence: number;
          label: string;
        }>;
      }
    | null
    | undefined;

  const detBoxes = Array.isArray(det?.boxes) ? det.boxes : [];
  const selectedDetBox =
    det?.selectedBoxId && detBoxes.length > 0
      ? detBoxes.find((b) => b.id === det.selectedBoxId) ?? null
      : null;

  const segFraction =
    typeof seg?.visibleHardCoralFraction === 'number'
      ? seg.visibleHardCoralFraction
      : typeof seg?.visibleSelectedFraction === 'number'
      ? seg.visibleSelectedFraction
      : null;

  const prep = survey.preprocessing as
    | {
        preprocessId?: string;
        previewUrl?: string;
        appliedToClassifier?: boolean;
        elapsedMs?: number;
        config?: {
          whiteBalance?: string;
          claheEnabled?: boolean;
          claheClipLimit?: number;
          contrastAlpha?: number;
          denoiseMethod?: string;
        };
      }
    | null
    | undefined;

  return (
    <div className="space-y-6">
      {/* Top Record Banner */}
      <div className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 print:break-inside-avoid print:shadow-none">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-semibold text-[var(--rg-text,#172D3B)]">Survey Record</h2>
              <SurveyStatusBadge status={survey.status} />
            </div>
            <p className="mt-1 font-mono text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
              ID: {survey.id} · Saved {formatUtcTimestamp(survey.createdAt)} · Rules:{' '}
              {survey.ruleVersion}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 print:hidden">
            <button
              type="button"
              disabled={exportingPdf}
              onClick={() => void handleExportPdf()}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {exportingPdf ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  Exporting PDF…
                </>
              ) : (
                <>
                  <FileDown className="h-3.5 w-3.5" aria-hidden="true" />
                  Export PDF report
                </>
              )}
            </button>
            {showPermalink && (
              <Link
                to={`/history/${survey.id}`}
                className="inline-flex min-h-[24px] items-center gap-1.5 rounded-md bg-[var(--rg-surface-muted,#EDF2F6)] px-3 py-1.5 text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:bg-[var(--rg-bg,#F4F7FA)] hover:text-[var(--rg-primary-hover,#05585B)]"
              >
                Open immutable record
                <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
              </Link>
            )}
          </div>
        </div>

        {pdfError && (
          <div className="mt-4">
            <ErrorAlert
              title="PDF report export failed"
              error={pdfError}
              onRetry={() => void handleExportPdf()}
            />
          </div>
        )}

        {/* Legacy v1 rule warning (A2) */}
        {survey.legacyRuleWarning && (
          <div className="mt-4 flex items-start gap-2 rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-3 text-xs text-[var(--rg-attention,#A65B13)]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <span className="max-w-[72ch]">{survey.legacyRuleWarning}</span>
          </div>
        )}

        {/* Independent Geo & Temporal Match Summary */}
        {(survey.temporalContext || survey.geographicalMatch) && (
          <div className="mt-3 flex flex-wrap gap-2 text-xs">
            {survey.geographicalMatch && (
              <span className="rounded bg-[var(--rg-surface-muted,#EDF2F6)] px-2.5 py-1 text-[var(--rg-text,#172D3B)]">
                Geo match: <strong className="font-mono">{survey.geographicalMatch}</strong>
              </span>
            )}
            {survey.temporalContext && (
              <span className="rounded bg-[var(--rg-surface-muted,#EDF2F6)] px-2.5 py-1 text-[var(--rg-text,#172D3B)]">
                Temporal context: <strong className="font-mono">{survey.temporalContext}</strong>
              </span>
            )}
          </div>
        )}

        {/* Unpaired / Provenance / System Warnings */}
        {survey.pairingStatus !== 'paired' && (
          <div
            role="note"
            className="mt-4 flex items-start gap-2.5 rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-3.5 text-sm text-[var(--rg-attention,#A65B13)]"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <div>
              <p className="font-semibold">
                {survey.pairingStatus === 'climate_unavailable'
                  ? 'Climate context unavailable (partial record)'
                  : 'Unpaired image and regional context'}
              </p>
              <p className="mt-0.5 max-w-[72ch] text-xs text-[var(--rg-text,#172D3B)]">
                {survey.pairingStatus === 'climate_unavailable'
                  ? 'Visual classification succeeded, but no cached NOAA observation was available for the selected region. Refresh regional climate data separately.'
                  : 'Image origin and selected NOAA virtual station are not verified as a paired geographic/temporal match. Regional satellite indicators cannot establish local colony causation, and no fused health score is calculated.'}
              </p>
            </div>
          </div>
        )}

        {survey.warnings.length > 0 && (
          <ul className="mt-3 space-y-1 text-xs text-[var(--rg-secondary,#526879)]">
            {survey.warnings.map((w, idx) => (
              <li key={idx} className="flex items-start gap-1.5">
                <Info
                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--rg-unknown,#64748B)]"
                  aria-hidden="true"
                />
                <span className="max-w-[72ch]">{w}</span>
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Main Two-Column Evidence Grid */}
      <div className="grid gap-6 lg:grid-cols-12 print:grid-cols-1">
        {/* Visual Patch & Classifier Output */}
        <section
          aria-labelledby="visual-evidence-heading"
          className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 lg:col-span-6 print:break-inside-avoid print:shadow-none"
        >
          <h3
            id="visual-evidence-heading"
            className="text-base font-semibold text-[var(--rg-text,#172D3B)]"
          >
            1. Visual Hard-Coral Patch Classification
          </h3>

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <figure className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-2.5">
              <AuthorizedImage
                src={survey.image.previewUrl}
                alt="Oriented uploaded reef image with EXIF stripped"
                className="h-44 w-full rounded bg-[var(--rg-panel,#FFFFFF)] object-contain"
              />
              <figcaption className="mt-1.5 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                Oriented original ({survey.image.width}×{survey.image.height} px)
              </figcaption>
            </figure>
            <figure className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-2.5">
              <AuthorizedImage
                src={survey.image.cropUrl}
                alt="Confirmed hard-coral region of interest patch"
                className="h-44 w-full rounded bg-[var(--rg-panel,#FFFFFF)] object-contain"
              />
              <figcaption className="mt-1.5 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                Analyzed ROI crop ({health?.roiMethod ?? 'manual'})
              </figcaption>
            </figure>
          </div>

          {health ? (
            <div className="mt-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <ClassificationBadge
                  rawLabel={health.rawLabel}
                  displayLabel={health.displayLabel}
                  reviewRequired={health.reviewRequired}
                />
                {health.elapsedMs !== null && health.elapsedMs !== undefined && (
                  <span className="font-mono text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                    Inference: {health.elapsedMs.toFixed(1)} ms
                  </span>
                )}
              </div>

              {health.reviewRequired && (
                <div className="rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-3 text-xs text-[var(--rg-attention,#A65B13)]">
                  <p className="max-w-[72ch]">
                    <strong>Review required:</strong> Top class softmax score is below the{' '}
                    <span className="tabular-nums">{health.threshold.toFixed(2)}</span> threshold.
                    Inspect the crop manually or capture a clearer hard-coral patch.
                  </p>
                </div>
              )}

              {scoresEntries.length > 0 && (
                <div className="space-y-2 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5">
                  <div className="text-xs font-semibold text-[var(--rg-text,#172D3B)]">
                    Class Softmax Scores (Binary Hard-Coral Domain)
                  </div>
                  {scoresEntries.map(([label, score]) => {
                    const pct = Math.max(0, Math.min(100, score * 100));
                    const isBleached = label === 'CORAL_BL';
                    return (
                      <div key={label} className="space-y-1">
                        <div className="flex justify-between text-xs tabular-nums">
                          <span className="font-medium text-[var(--rg-text,#172D3B)]">
                            {label === 'CORAL'
                              ? 'Healthy hard coral (CORAL)'
                              : label === 'CORAL_BL'
                              ? 'Bleached hard coral (CORAL_BL)'
                              : label}
                          </span>
                          <span className="font-mono font-semibold text-[var(--rg-text,#172D3B)]">
                            {score.toFixed(4)} ({pct.toFixed(1)}%)
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--rg-border,#DCE5EB)]">
                          <div
                            className={`h-full rounded-full ${
                              isBleached
                                ? 'bg-[var(--rg-attention,#A65B13)]'
                                : 'bg-[var(--rg-healthy,#16734B)]'
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                  <p className="max-w-[72ch] pt-1 text-xs text-[var(--rg-secondary,#526879)]">
                    Caveat: Softmax is not calibrated ecological certainty. Output applies strictly
                    to the confirmed hard-coral ROI; no species, disease, or whole-reef health claim
                    is implied.
                  </p>
                </div>
              )}

              <details className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5 text-xs">
                <summary className="cursor-pointer font-semibold text-[var(--rg-text,#172D3B)]">
                  Model, Runtime &amp; Image Provenance Details
                </summary>
                <dl className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <div>
                    <dt className="text-[var(--rg-secondary,#526879)]">Model ID</dt>
                    <dd
                      className="truncate font-mono text-[var(--rg-text,#172D3B)]"
                      title={health.modelId}
                    >
                      {health.modelId}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--rg-secondary,#526879)]">
                      Pinned Revision &amp; Device
                    </dt>
                    <dd
                      className="truncate font-mono text-[var(--rg-text,#172D3B)] tabular-nums"
                      title={health.revision}
                    >
                      {health.revision.slice(0, 12)}… ({health.device})
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--rg-secondary,#526879)]">Runtime</dt>
                    <dd
                      className="truncate font-mono text-[var(--rg-text,#172D3B)]"
                      title={health.runtimeVersion}
                    >
                      {health.runtimeVersion}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[var(--rg-secondary,#526879)]">Image SHA-256</dt>
                    <dd
                      className="truncate font-mono text-[var(--rg-text,#172D3B)] tabular-nums"
                      title={survey.image.originalSha256}
                    >
                      {survey.image.originalSha256.slice(0, 16)}…
                    </dd>
                  </div>
                  <div className="sm:col-span-2">
                    <dt className="text-[var(--rg-secondary,#526879)]">Image Origin</dt>
                    <dd className="text-[var(--rg-text,#172D3B)]">
                      {survey.imageOrigin.provenance === 'known'
                        ? survey.imageOrigin.label || 'Known site'
                        : 'Unknown (unverified)'}
                      {survey.imageOrigin.capturedOn ? ` · ${survey.imageOrigin.capturedOn}` : ''}
                    </dd>
                  </div>
                </dl>
              </details>
            </div>
          ) : (
            <p className="mt-4 text-sm text-[var(--rg-secondary,#526879)]">
              No visual classifier result recorded.
            </p>
          )}

          {/* Optional S11 SegFormer / SAM2 Summary */}
          {seg && (
            <div className="mt-5 space-y-3 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5 print:break-inside-avoid">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="flex items-center gap-1.5 text-xs font-semibold text-[var(--rg-text,#172D3B)]">
                  <Layers className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
                  {seg.method === 'sam2_prompt'
                    ? 'Experimental SAM2.1 Prompt Segmentation'
                    : 'Experimental SegFormer Segmentation (P1)'}
                </h4>
                {(seg.allowlistVersion || seg.method) && (
                  <span className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
                    {seg.allowlistVersion ?? seg.method}
                  </span>
                )}
              </div>

              {segFraction !== null && (
                <div className="rounded-md bg-[var(--rg-panel,#FFFFFF)] px-3 py-2 text-xs tabular-nums">
                  <span className="text-[var(--rg-secondary,#526879)]">
                    Visible image pixel fraction (not reef-wide coverage):{' '}
                  </span>
                  <strong className="font-mono text-[var(--rg-primary-ink,#066D70)]">
                    {(segFraction * 100).toFixed(2)}%
                  </strong>
                  {typeof seg.hardCoralPixelCount === 'number' && (
                    <span className="ml-1 font-mono text-[var(--rg-secondary,#526879)]">
                      ({seg.hardCoralPixelCount.toLocaleString()} px)
                    </span>
                  )}
                </div>
              )}

              {seg.overlayUrl && (
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs print:hidden">
                    <label className="inline-flex min-h-[28px] items-center gap-1.5 font-medium text-[var(--rg-text,#172D3B)]">
                      <input
                        type="checkbox"
                        checked={showSegOverlay}
                        onChange={(e) => setShowSegOverlay(e.target.checked)}
                        className="h-4 w-4 accent-[var(--rg-primary,#087F83)]"
                      />
                      Show segmentation overlay
                    </label>
                    <label className="inline-flex min-h-[28px] items-center gap-2 text-[var(--rg-secondary,#526879)] tabular-nums">
                      <span>Overlay opacity ({segOpacity}%)</span>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        value={segOpacity}
                        disabled={!showSegOverlay}
                        onChange={(e) => setSegOpacity(Number(e.target.value))}
                        className="w-24 accent-[var(--rg-primary,#087F83)]"
                      />
                    </label>
                  </div>
                  <div className="grid gap-3 sm:grid-cols-2">
                    <figure className="overflow-hidden rounded-lg bg-[var(--rg-panel,#FFFFFF)] p-2">
                      <AuthorizedImage
                        src={survey.image.previewUrl}
                        alt="Original uploaded reef scene"
                        className="max-h-48 w-full object-contain"
                      />
                      <figcaption className="mt-1.5 text-center text-xs text-[var(--rg-secondary,#526879)]">
                        Original
                      </figcaption>
                    </figure>
                    <figure className="overflow-hidden rounded-lg bg-[var(--rg-panel,#FFFFFF)] p-2">
                      <div className="relative">
                        <AuthorizedImage
                          src={survey.image.previewUrl}
                          alt="Original reef scene beneath segmentation overlay"
                          className="max-h-48 w-full object-contain"
                        />
                        {showSegOverlay && (
                          <AuthorizedImage
                            src={seg.overlayUrl}
                            alt={
                              seg.method === 'sam2_prompt'
                                ? 'Saved SAM2.1 prompt overlay'
                                : 'Saved SegFormer semantic overlay'
                            }
                            style={{ opacity: segOpacity / 100 }}
                            className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                          />
                        )}
                      </div>
                      <figcaption className="mt-1.5 text-center text-xs text-[var(--rg-secondary,#526879)]">
                        {showSegOverlay
                          ? seg.method === 'sam2_prompt'
                            ? `SAM2.1 Overlay (${segOpacity}%)`
                            : `SegFormer Overlay (${segOpacity}%)`
                          : 'Overlay hidden'}
                      </figcaption>
                    </figure>
                  </div>
                </div>
              )}

              {Array.isArray(seg.classCounts) && seg.classCounts.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {seg.classCounts
                    .filter((c) => c.isHardCoral)
                    .map((c) => (
                      <span
                        key={c.classId}
                        className="rounded bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-0.5 text-xs text-[var(--rg-text,#172D3B)] tabular-nums"
                      >
                        #{c.classId} {c.label} ({(c.fraction * 100).toFixed(1)}%)
                      </span>
                    ))}
                </div>
              )}

              {seg.method === 'sam2_prompt' && (
                <div className="rounded-md bg-[var(--rg-panel,#FFFFFF)] px-3 py-2 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                  {seg.modelId && (
                    <span>
                      Model:{' '}
                      <span className="font-mono text-[var(--rg-text,#172D3B)]">
                        {seg.modelId}
                      </span>
                      {' · '}
                    </span>
                  )}
                  {typeof seg.predictedIou === 'number' && (
                    <span>
                      Predicted IoU:{' '}
                      <strong className="font-mono text-[var(--rg-text,#172D3B)]">
                        {seg.predictedIou.toFixed(3)}
                      </strong>
                      {' · '}
                    </span>
                  )}
                  <span>
                    Prompt: {seg.prompt?.points?.length ?? 0} pt(s)
                    {seg.prompt?.box
                      ? ` · box (${seg.prompt.box.x.toFixed(3)}, ${seg.prompt.box.y.toFixed(
                          3,
                        )}, ${seg.prompt.box.w.toFixed(3)}, ${seg.prompt.box.h.toFixed(3)})`
                      : ''}
                  </span>
                </div>
              )}

              {seg.sam2Prompt && (
                <div className="space-y-1.5 rounded-md bg-[var(--rg-panel,#FFFFFF)] p-3 text-xs text-[var(--rg-text,#172D3B)] tabular-nums">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold">SAM2.1 Prompt Refinement</span>
                    {seg.sam2Prompt.modelId && (
                      <span className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
                        {seg.sam2Prompt.modelId}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-[var(--rg-secondary,#526879)]">
                    Selected foreground:{' '}
                    <strong className="font-mono text-[var(--rg-primary-ink,#066D70)]">
                      {typeof seg.sam2Prompt.visibleSelectedFraction === 'number'
                        ? `${(seg.sam2Prompt.visibleSelectedFraction * 100).toFixed(2)}%`
                        : '—'}
                    </strong>
                    {typeof seg.sam2Prompt.predictedIou === 'number' &&
                      ` · IoU ${seg.sam2Prompt.predictedIou.toFixed(3)}`}
                    {` · ${seg.sam2Prompt.prompt?.points?.length ?? 0} pt(s)`}
                    {seg.sam2Prompt.prompt?.box
                      ? ` · box (${seg.sam2Prompt.prompt.box.x.toFixed(
                          3,
                        )}, ${seg.sam2Prompt.prompt.box.y.toFixed(
                          3,
                        )}, ${seg.sam2Prompt.prompt.box.w.toFixed(
                          3,
                        )}, ${seg.sam2Prompt.prompt.box.h.toFixed(3)})`
                      : ''}
                  </p>
                </div>
              )}
            </div>
          )}

          {/* Optional v0.3 Coral Detection Provenance */}
          {det && (
            <div className="mt-5 space-y-2 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5 text-xs print:break-inside-avoid">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="flex items-center gap-1.5 font-semibold text-[var(--rg-text,#172D3B)]">
                  <ScanSearch
                    className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]"
                    aria-hidden="true"
                  />
                  Coral Region Detection Provenance (YOLO11)
                </h4>
                {det.modelId && (
                  <span className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
                    {det.modelId}
                    {det.revision ? `@${det.revision.slice(0, 12)}` : ''}
                  </span>
                )}
              </div>
              <div className="rounded-md bg-[var(--rg-panel,#FFFFFF)] px-3 py-2 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                <span>
                  Candidate boxes:{' '}
                  <strong className="font-mono text-[var(--rg-text,#172D3B)]">
                    {detBoxes.length}
                  </strong>
                </span>
                {typeof det.confidenceThreshold === 'number' && (
                  <span>
                    {' · '}Threshold:{' '}
                    <strong className="font-mono text-[var(--rg-text,#172D3B)]">
                      {det.confidenceThreshold.toFixed(2)}
                    </strong>
                  </span>
                )}
                <span>
                  {' · '}Selected box:{' '}
                  <strong className="font-mono text-[var(--rg-text,#172D3B)]">
                    {det.selectedBoxId ?? 'None'}
                  </strong>
                </span>
                {selectedDetBox && (
                  <span>
                    {' '}
                    ({selectedDetBox.label}, {(selectedDetBox.confidence * 100).toFixed(1)}%)
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Optional v0.3 ViT Visual Explainability */}
          {survey.xai && <VitXaiPanel xai={survey.xai} cropUrl={survey.image.cropUrl} />}

          {/* Optional v0.3 Morphology Taxonomy */}
          {survey.taxonomy && (
            <div className="mt-5">
              <TaxonomyResultPanel
                enabled={false}
                embedded
                result={{
                  taxonomyId: survey.taxonomy.taxonomyId ?? survey.id,
                  uploadId: survey.taxonomy.uploadId ?? survey.image.uploadId,
                  status: survey.taxonomy.status,
                  level: survey.taxonomy.level,
                  predictedClass: survey.taxonomy.predictedClass,
                  displayLabel: survey.taxonomy.displayLabel,
                  scores: survey.taxonomy.scores,
                  confidence: survey.taxonomy.confidence,
                  threshold: survey.taxonomy.threshold,
                  reviewRequired: survey.taxonomy.reviewRequired,
                  modelId: survey.taxonomy.modelId,
                  revision: survey.taxonomy.revision,
                  device: survey.taxonomy.device,
                  roi: survey.taxonomy.roi,
                  elapsedMs: survey.taxonomy.elapsedMs,
                  warnings: survey.taxonomy.warnings,
                }}
                readOnly
              />
            </div>
          )}

          {/* Optional v0.3 OpenCV Preprocessing Metadata */}
          {prep && (
            <div className="mt-5 space-y-2 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5 text-xs print:break-inside-avoid">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="flex items-center gap-1.5 font-semibold text-[var(--rg-text,#172D3B)]">
                  <SlidersHorizontal
                    className="h-3.5 w-3.5 text-[var(--rg-primary,#087F83)]"
                    aria-hidden="true"
                  />
                  OpenCV Underwater Visual Preprocessing (v0.3)
                </h4>
                <span className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
                  appliedToClassifier={String(prep.appliedToClassifier ?? false)}
                </span>
              </div>
              {prep.config && (
                <p className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
                  WB={prep.config.whiteBalance ?? '—'} · CLAHE={String(prep.config.claheEnabled ?? false)}{' '}
                  (clip {prep.config.claheClipLimit ?? '—'}) · Contrast={prep.config.contrastAlpha ?? '—'} ·
                  Denoise={prep.config.denoiseMethod ?? '—'}
                </p>
              )}
              {prep.previewUrl && (
                <AuthorizedImage
                  src={prep.previewUrl}
                  alt="Saved OpenCV visual preprocessing preview"
                  className="max-h-40 rounded bg-[var(--rg-panel,#FFFFFF)] object-contain"
                />
              )}
            </div>
          )}
        </section>

        {/* NOAA Regional Context */}
        <section
          aria-labelledby="noaa-evidence-heading"
          className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 lg:col-span-6 print:break-inside-avoid print:shadow-none"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3
              id="noaa-evidence-heading"
              className="text-base font-semibold text-[var(--rg-text,#172D3B)]"
            >
              2. NOAA Regional Environmental Context
            </h3>
            {climate && <ClimateStatusBadge status={climate.status} delayed={climate.delayed} />}
          </div>

          {!survey.environmentRegionId ? (
            <div className="mt-4 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-4 text-sm text-[var(--rg-secondary,#526879)]">
              No monitoring region was selected for this survey.
            </div>
          ) : !climate || climate.status === 'unavailable' || !climate.latest ? (
            <div className="mt-4 space-y-2 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-4 text-sm text-[var(--rg-secondary,#526879)]">
              <p className="font-medium text-[var(--rg-text,#172D3B)]">
                Regional NOAA snapshot unavailable ({climate?.stationName ?? survey.environmentRegionId})
              </p>
              <p className="max-w-[72ch] text-xs">
                {climate?.warnings.join(' ') ||
                  'No cached observations were present at or before the requested date.'}
              </p>
            </div>
          ) : (
            <div className="mt-4 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3">
                <div>
                  <div className="text-sm font-semibold text-[var(--rg-text,#172D3B)]">
                    {climate.stationName}
                  </div>
                  <div className="text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                    Observation date: <strong>{climate.observationDate ?? '—'}</strong> · Fetched:{' '}
                    {formatUtcTimestamp(climate.fetchedAt)}
                    {survey.environmentAsOf ? ` · As-of: ${survey.environmentAsOf}` : ''}
                  </div>
                </div>
                <AlertCodeBadge
                  code={climate.latest.alert_code}
                  label={climate.latestAlertLabel}
                />
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3">
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">SST (90th HS)</div>
                  <div className="mt-1 text-lg font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {formatNumber(climate.latest.sst_c, 2)} °C
                  </div>
                </div>
                <div className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3">
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">SST Anomaly</div>
                  <div className="mt-1 text-lg font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {climate.latest.anomaly_c !== null && climate.latest.anomaly_c !== undefined
                      ? `${climate.latest.anomaly_c >= 0 ? '+' : ''}${formatNumber(
                          climate.latest.anomaly_c,
                          2,
                        )} °C`
                      : '—'}
                  </div>
                </div>
                <div className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3">
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">HotSpot (&gt;0)</div>
                  <div className="mt-1 text-lg font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {formatNumber(climate.latest.hotspot_c, 2)} °C
                  </div>
                </div>
                <div className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3">
                  <div className="text-xs text-[var(--rg-secondary,#526879)]">DHW</div>
                  <div className="mt-1 text-lg font-semibold text-[var(--rg-text,#172D3B)] tabular-nums">
                    {formatNumber(climate.latest.dhw_c_weeks, 2)} °C-w
                  </div>
                </div>
              </div>

              <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
                5 km regional satellite virtual station indicator (
                {climate.marker
                  ? `${climate.marker.lat.toFixed(3)}, ${climate.marker.lon.toFixed(3)}`
                  : 'coordinates pending'}
                ). Not an in-situ colony logger.
              </p>
            </div>
          )}

          {/* Rule-based Recommendations */}
          <div className="mt-6 border-t border-[var(--rg-border,#DCE5EB)] pt-4">
            <h4 className="flex items-center gap-1.5 text-sm font-semibold text-[var(--rg-text,#172D3B)]">
              <ShieldCheck
                className="h-4 w-4 text-[var(--rg-primary,#087F83)]"
                aria-hidden="true"
              />
              Rule-Based Decision-Support Notes ({survey.ruleVersion})
            </h4>
            {survey.legacyRuleWarning && (
              <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-attention,#A65B13)]">
                Historical <span className="font-mono">{survey.ruleVersion}</span> stored output
                (original pairing status: <span className="font-mono">{survey.pairingStatus}</span>) —
                not current <span className="font-mono">evidence-v2</span> interpretation.
              </p>
            )}
            <ul className="mt-3 space-y-2.5">
              {survey.recommendations.map((rec) => (
                <li
                  key={rec.ruleId}
                  className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5 text-xs"
                >
                  <div className="flex items-center gap-1.5 font-mono text-xs font-semibold text-[var(--rg-primary-ink,#066D70)]">
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    {rec.ruleId}
                  </div>
                  <p className="mt-1 max-w-[72ch] text-sm text-[var(--rg-text,#172D3B)]">
                    {rec.text}
                  </p>
                  {rec.evidence.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {rec.evidence.map((ev, i) => (
                        <span
                          key={i}
                          className="break-all rounded bg-[var(--rg-panel,#FFFFFF)] px-2 py-0.5 font-mono text-xs text-[var(--rg-secondary,#526879)] tabular-nums"
                        >
                          {ev}
                        </span>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          </div>

          {survey.notes && (
            <div className="mt-4 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5 text-xs">
              <div className="font-semibold text-[var(--rg-secondary,#526879)]">Operator Notes</div>
              <p className="mt-1 max-w-[72ch] whitespace-pre-wrap text-[var(--rg-text,#172D3B)]">
                {survey.notes}
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
