import { useState } from 'react';
import { ScanSearch } from 'lucide-react';
import {
  detectUploadCoral,
  type DetectionBox,
  type DetectionResponse,
} from '../lib/v03_detection_taxonomy';
import type { RoiBox } from '../types/api';
import { AuthorizedImage } from './AuthorizedImage';

interface DetectionOverlayPanelProps {
  uploadId: string;
  previewUrl: string;
  enabled: boolean;
  embedded?: boolean;
  preprocessId?: string | null;
  result: DetectionResponse | null;
  selectedBoxId?: string | null;
  sam2Enabled?: boolean;
  sam2Busy?: boolean;
  onResultChange: (next: DetectionResponse | null) => void;
  onSelectBoxAsRoi: (roi: RoiBox, box: DetectionBox) => void;
  onPromptSam2WithBox?: (roi: RoiBox, box: DetectionBox) => void;
}

export function DetectionOverlayPanel({
  uploadId,
  previewUrl,
  enabled,
  embedded = false,
  preprocessId = null,
  result,
  selectedBoxId = null,
  sam2Enabled = false,
  sam2Busy = false,
  onResultChange,
  onSelectBoxAsRoi,
  onPromptSam2WithBox,
}: DetectionOverlayPanelProps) {
  const [minConfidence, setMinConfidence] = useState<number>(0.25);
  const [internalSelectedId, setInternalSelectedId] = useState<string | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!enabled) {
    return null;
  }

  const filteredBoxes = (result?.boxes ?? []).filter(
    (b) => b.confidence >= minConfidence,
  );
  const activeSelectedId = selectedBoxId ?? internalSelectedId;
  const activeBox =
    filteredBoxes.find((b) => b.id === activeSelectedId) ?? filteredBoxes[0] ?? null;

  const handleSelectBox = (box: DetectionBox) => {
    setInternalSelectedId(box.id);
    onSelectBoxAsRoi({ x: box.x, y: box.y, w: box.w, h: box.h }, box);
  };

  const handleRunDetect = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await detectUploadCoral(uploadId, {
        confidenceThreshold: minConfidence,
        preprocessId,
      });
      onResultChange(resp);
      setInternalSelectedId(resp.boxes[0]?.id ?? null);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Coral detection failed.',
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      aria-label="YOLO11 coral colony region detection"
      className={
        embedded
          ? 'space-y-3 rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-4'
          : 'space-y-3 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4'
      }
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ScanSearch className="h-4 w-4 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-[var(--rg-text,#172D3B)]">
            Coral Region Detection (Experimental Localization)
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex min-h-[36px] items-center gap-2 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
            <span>Min confidence: {minConfidence.toFixed(2)}</span>
            <input
              type="range"
              aria-label="Minimum detection confidence threshold"
              min={0.1}
              max={0.9}
              step={0.05}
              value={minConfidence}
              onChange={(e) => setMinConfidence(Number(e.target.value))}
              className="accent-[var(--rg-primary,#087F83)]"
            />
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={handleRunDetect}
            className="min-h-[36px] rounded-md bg-[var(--rg-sidebar,#102D43)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#173E5C] disabled:opacity-60"
          >
            {busy ? 'Detecting…' : 'Detect Coral Regions'}
          </button>
        </div>
      </div>

      {errorMsg && (
        <p role="alert" className="text-xs font-medium text-[var(--rg-alert,#AD3737)]">
          {errorMsg}
        </p>
      )}

      {result && (
        <div className="space-y-3">
          <div className="relative inline-block max-w-full overflow-hidden rounded-lg bg-slate-900/5">
            <AuthorizedImage
              src={previewUrl}
              alt="Coral detection base preview"
              className="block max-h-80 w-auto max-w-full object-contain"
              draggable={false}
            />
            {filteredBoxes.map((box) => {
              const isSelected = box.id === (activeBox?.id ?? null);
              return (
                <button
                  key={box.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => handleSelectBox(box)}
                  style={{
                    left: `${box.x * 100}%`,
                    top: `${box.y * 100}%`,
                    width: `${box.w * 100}%`,
                    height: `${box.h * 100}%`,
                  }}
                  title={`${box.id} · ${box.label} (${(box.confidence * 100).toFixed(1)}%) — click to select`}
                  className={`absolute border-2 text-left transition-colors ${
                    isSelected
                      ? 'border-amber-400 bg-amber-400/25 ring-2 ring-amber-300'
                      : 'border-[var(--rg-primary,#087F83)] bg-[var(--rg-primary,#087F83)]/10 hover:bg-[var(--rg-primary,#087F83)]/20'
                  }`}
                >
                  <span
                    className={`inline-block px-1.5 py-0.5 font-mono text-xs leading-tight text-white ${
                      isSelected ? 'bg-amber-700/95' : 'bg-[var(--rg-sidebar,#102D43)]/90'
                    }`}
                  >
                    {box.id} {box.label} {(box.confidence * 100).toFixed(0)}%
                  </span>
                </button>
              );
            })}
          </div>

          {filteredBoxes.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {filteredBoxes.map((box) => {
                const isSelected = box.id === (activeBox?.id ?? null);
                return (
                  <button
                    key={`pill-${box.id}`}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => handleSelectBox(box)}
                    className={`min-h-[36px] rounded-md border px-2.5 py-1.5 text-xs font-medium tabular-nums transition-colors ${
                      isSelected
                        ? 'border-amber-500 bg-[var(--rg-attention-bg,#FDF6EC)] text-[var(--rg-text,#172D3B)]'
                        : 'border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-secondary,#526879)] hover:border-[var(--rg-primary,#087F83)] hover:text-[var(--rg-text,#172D3B)]'
                    }`}
                  >
                    <span className="font-mono">{box.id}</span> · {box.label} (
                    {(box.confidence * 100).toFixed(1)}%)
                  </button>
                );
              })}
            </div>
          )}

          {activeBox && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-[var(--rg-attention-bg,#FDF6EC)] p-3 text-xs text-[var(--rg-text,#172D3B)]">
              <div className="tabular-nums">
                <span className="font-semibold">Selected Box:</span>{' '}
                <span className="font-mono font-semibold">{activeBox.id}</span> ({activeBox.label} ·{' '}
                {(activeBox.confidence * 100).toFixed(1)}%) ·{' '}
                <span className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
                  ({activeBox.x.toFixed(3)}, {activeBox.y.toFixed(3)}, {activeBox.w.toFixed(3)},{' '}
                  {activeBox.h.toFixed(3)})
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleSelectBox(activeBox)}
                  className="min-h-[36px] rounded-md border border-[var(--rg-primary-ink,#066D70)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-primary-ink,#066D70)] hover:bg-[var(--rg-bg,#F4F7FA)]"
                >
                  Use Box as ROI
                </button>
                {sam2Enabled && onPromptSam2WithBox && (
                  <button
                    type="button"
                    disabled={sam2Busy}
                    onClick={() => {
                      setInternalSelectedId(activeBox.id);
                      onPromptSam2WithBox(
                        { x: activeBox.x, y: activeBox.y, w: activeBox.w, h: activeBox.h },
                        activeBox,
                      );
                    }}
                    className="min-h-[36px] rounded-md bg-[var(--rg-primary-ink,#066D70)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:opacity-60"
                  >
                    {sam2Busy ? 'Prompting SAM2.1…' : 'Prompt SAM2.1 from Selected Box'}
                  </button>
                )}
              </div>
            </div>
          )}

          <div
            className={`rounded-lg p-3 text-xs text-[var(--rg-text,#172D3B)] ${
              embedded ? 'bg-[var(--rg-panel,#FFFFFF)]' : 'bg-[var(--rg-surface-muted,#EDF2F6)]'
            }`}
          >
            <p className="tabular-nums">
              {filteredBoxes.length} region{filteredBoxes.length === 1 ? '' : 's'} shown
              (model <span className="font-mono">{result.modelId}</span> ·{' '}
              {result.elapsedMs.toFixed(0)} ms)
            </p>
            <p className="mt-1 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
              Click any detected box to use it as the ROI or prompt SAM2.1 refinement, then adjust in the ROI editor if needed. Manual hard-coral confirmation remains mandatory.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}
