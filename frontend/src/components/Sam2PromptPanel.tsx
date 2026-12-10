import React, { useEffect, useRef, useState } from 'react';
import { Crosshair, Eye, EyeOff, Trash2, Undo2 } from 'lucide-react';
import {
  segmentUploadSam2,
  type Sam2Point,
  type Sam2SegmentResponse,
} from '../lib/v03_vision';
import type { RoiBox } from '../types/api';
import { AuthorizedImage } from './AuthorizedImage';

interface Sam2PromptPanelProps {
  uploadId: string;
  previewUrl: string;
  enabled: boolean;
  embedded?: boolean;
  currentRoi: RoiBox;
  preprocessId?: string | null;
  selectedDetectionBoxId?: string | null;
  boxPromptSignal?: number;
  externalBusy?: boolean;
  externalError?: string | null;
  result: Sam2SegmentResponse | null;
  onResultChange: (next: Sam2SegmentResponse | null) => void;
  onApplyRoi: (roi: RoiBox) => void;
}

export function Sam2PromptPanel({
  uploadId,
  previewUrl,
  enabled,
  embedded = false,
  currentRoi,
  preprocessId = null,
  selectedDetectionBoxId = null,
  boxPromptSignal = 0,
  externalBusy = false,
  externalError = null,
  result,
  onResultChange,
  onApplyRoi,
}: Sam2PromptPanelProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [points, setPoints] = useState<Sam2Point[]>([]);
  const [activeLabel, setActiveLabel] = useState<1 | 0>(1);
  const [includeBox, setIncludeBox] = useState<boolean>(Boolean(selectedDetectionBoxId));
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (boxPromptSignal > 0) {
      setIncludeBox(true);
      setShowOverlay(true);
      setErrorMsg(null);
    }
  }, [boxPromptSignal]);

  if (!enabled) {
    return null;
  }

  const isBusy = busy || externalBusy;
  const displayedError = errorMsg ?? externalError;

  const handleImageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const img = imgRef.current;
    if (!img) return;
    const rect = img.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    setPoints((prev) =>
      prev.length >= 16
        ? prev
        : [...prev, { x: Number(nx.toFixed(4)), y: Number(ny.toFixed(4)), label: activeLabel }],
    );
  };

  const handleRunSam2 = async () => {
    if (points.length === 0 && !includeBox) {
      setErrorMsg('Click at least one prompt point on the image or enable the ROI box prompt.');
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await segmentUploadSam2(uploadId, {
        points,
        box: includeBox ? currentRoi : null,
        preprocessId,
      });
      onResultChange(resp);
      setShowOverlay(true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'SAM2 segmentation failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      aria-label="SAM2.1 promptable coral segmentation"
      className={
        embedded
          ? 'space-y-3 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-4'
          : 'space-y-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4'
      }
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Crosshair className="h-4 w-4 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-[var(--rg-text,#172D3B)]">
              SAM2.1 Promptable Foreground Mask (Experimental)
            </h3>
          </div>
          <p className="mt-0.5 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
            Workflow: optional YOLO11 box or click prompt points → Run SAM2.1 mask → apply to confirmed ROI.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setActiveLabel(1)}
            className={`min-h-[36px] rounded-md px-2.5 py-1.5 text-xs font-medium ${
              activeLabel === 1
                ? 'bg-[var(--rg-primary-ink,#066D70)] text-white'
                : 'border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
            }`}
          >
            + Foreground Point
          </button>
          <button
            type="button"
            onClick={() => setActiveLabel(0)}
            className={`min-h-[36px] rounded-md px-2.5 py-1.5 text-xs font-medium ${
              activeLabel === 0
                ? 'bg-[var(--rg-alert,#AD3737)] text-white'
                : 'border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
            }`}
          >
            − Background Point
          </button>
          <button
            type="button"
            disabled={points.length === 0}
            onClick={() => setPoints((prev) => prev.slice(0, -1))}
            className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)] disabled:opacity-50"
          >
            <Undo2 className="h-3.5 w-3.5" aria-hidden="true" />
            Undo
          </button>
          <button
            type="button"
            disabled={points.length === 0 && !result}
            onClick={() => {
              setPoints([]);
              onResultChange(null);
            }}
            className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)] disabled:opacity-50"
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            Clear
          </button>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--rg-secondary,#526879)]">
        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex min-h-[36px] items-center gap-2">
            <input
              type="checkbox"
              checked={includeBox}
              onChange={(e) => setIncludeBox(e.target.checked)}
              className="h-4 w-4 accent-[var(--rg-primary,#087F83)]"
            />
            <span>Include current ROI box as SAM2 bounding-box prompt</span>
          </label>
          {includeBox && selectedDetectionBoxId && (
            <span className="rounded bg-[var(--rg-attention-bg,#FDF6EC)] px-2.5 py-1 font-mono text-xs font-medium text-[var(--rg-attention,#A65B13)]">
              YOLO11 box: {selectedDetectionBoxId}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {result && (
            <button
              type="button"
              onClick={() => setShowOverlay((v) => !v)}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)]"
            >
              {showOverlay ? (
                <>
                  <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
                  Show Original
                </>
              ) : (
                <>
                  <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                  Show SAM2 Mask
                </>
              )}
            </button>
          )}
          <button
            type="button"
            disabled={isBusy || (points.length === 0 && !includeBox)}
            onClick={handleRunSam2}
            className="min-h-[36px] rounded-md bg-[var(--rg-sidebar,#102D43)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#173E5C] disabled:opacity-60"
          >
            {isBusy
              ? 'Running SAM2…'
              : `Run SAM2 Prompt (${points.length} pts${includeBox ? ' + box' : ''})`}
          </button>
        </div>
      </div>

      <div>
        <div
          role="button"
          tabIndex={0}
          aria-label="Click to add SAM2 foreground or background prompt points"
          onClick={handleImageClick}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              setPoints((prev) =>
                prev.length >= 16 ? prev : [...prev, { x: 0.5, y: 0.5, label: activeLabel }],
              );
            }
          }}
          className="relative inline-block max-w-full touch-manipulation cursor-crosshair overflow-hidden rounded-lg bg-slate-900/5"
        >
          <AuthorizedImage
            ref={imgRef}
            src={previewUrl}
            alt="SAM2 prompt canvas"
            className="block max-h-80 w-auto max-w-full object-contain"
            draggable={false}
          />
          {result && showOverlay && (
            <AuthorizedImage
              src={result.overlayUrl}
              alt="SAM2 binary foreground mask overlay"
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              draggable={false}
            />
          )}
          {includeBox && (
            <div
              style={{
                left: `${currentRoi.x * 100}%`,
                top: `${currentRoi.y * 100}%`,
                width: `${currentRoi.w * 100}%`,
                height: `${currentRoi.h * 100}%`,
              }}
              className="pointer-events-none absolute border-2 border-dashed border-amber-400"
            />
          )}
          {points.map((pt, idx) => (
            <span
              key={`${idx}-${pt.x}-${pt.y}`}
              style={{ left: `${pt.x * 100}%`, top: `${pt.y * 100}%` }}
              className={`pointer-events-none absolute h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow ${
                pt.label === 1 ? 'bg-[var(--rg-primary,#087F83)]' : 'bg-[var(--rg-alert,#AD3737)]'
              }`}
            />
          ))}
        </div>
      </div>

      {displayedError && (
        <p role="alert" className="text-xs font-medium text-[var(--rg-alert,#AD3737)]">
          {displayedError}
        </p>
      )}

      {result && (
        <div
          className={`flex flex-wrap items-center justify-between gap-2 rounded-lg p-3 text-xs text-[var(--rg-text,#172D3B)] ${
            embedded ? 'bg-[var(--rg-panel,#FFFFFF)]' : 'bg-[var(--rg-surface-muted,#EDF2F6)]'
          }`}
        >
          <div className="space-y-0.5 tabular-nums">
            <p>
              Selected foreground:{' '}
              <span className="font-mono font-semibold text-[var(--rg-primary-ink,#066D70)]">
                {(result.visibleSelectedFraction * 100).toFixed(1)}%
              </span>{' '}
              ({result.hardCoralPixelCount.toLocaleString()} px)
              {result.predictedIou !== null && result.predictedIou !== undefined && (
                <> · IoU score {result.predictedIou.toFixed(3)}</>
              )}{' '}
              · {result.elapsedMs.toFixed(0)} ms
            </p>
            <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
              Class-agnostic prompt mask only — verify hard coral manually before submitting.
            </p>
          </div>
          {result.roiCandidate && (
            <button
              type="button"
              onClick={() => onApplyRoi(result.roiCandidate!)}
              className="min-h-[36px] rounded-md border border-[var(--rg-primary-ink,#066D70)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:bg-[var(--rg-bg,#F4F7FA)]"
            >
              Use SAM2 ROI Box
            </button>
          )}
        </div>
      )}
    </section>
  );
}
