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
      className="rounded-xl border border-[var(--rg-border)] bg-[var(--rg-surface)] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ScanSearch className="h-4 w-4 text-[#087F83]" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-[#172D3B]">
            Coral Region Detection (Experimental Localization)
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-[var(--rg-muted)] tabular-nums">
            <span>Min confidence: {minConfidence.toFixed(2)}</span>
            <input
              type="range"
              aria-label="Minimum detection confidence threshold"
              min={0.1}
              max={0.9}
              step={0.05}
              value={minConfidence}
              onChange={(e) => setMinConfidence(Number(e.target.value))}
              className="accent-[var(--rg-accent)]"
            />
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={handleRunDetect}
            className="min-h-[36px] rounded-md bg-[#102D43] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#173E5C] disabled:opacity-60"
          >
            {busy ? 'Detecting…' : 'Detect Coral Regions'}
          </button>
        </div>
      </div>

      {errorMsg && (
        <p role="alert" className="mt-2 text-xs font-medium text-[#AD3737]">
          {errorMsg}
        </p>
      )}

      {result && (
        <div className="mt-3 space-y-3">
          <div className="relative inline-block max-w-full overflow-hidden rounded-lg border border-[#DCE5EB] bg-slate-900/5">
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
                      : 'border-[#087F83] bg-[#087F83]/10 hover:bg-[#087F83]/20'
                  }`}
                >
                  <span
                    className={`inline-block px-1 text-[10px] font-mono text-white ${
                      isSelected ? 'bg-amber-600/95' : 'bg-[#102D43]/85'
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
                    className={`rounded-md border px-2.5 py-1 text-xs font-medium tabular-nums transition-colors ${
                      isSelected
                        ? 'border-amber-500 bg-amber-50 text-[#102D43]'
                        : 'border-[#DCE5EB] bg-white text-[#526879] hover:border-[#087F83]'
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
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50/70 p-2.5 text-xs text-[#172D3B]">
              <div className="tabular-nums">
                <span className="font-semibold">Selected Box:</span>{' '}
                <span className="font-mono font-semibold">{activeBox.id}</span> ({activeBox.label} ·{' '}
                {(activeBox.confidence * 100).toFixed(1)}%) ·{' '}
                <span className="font-mono text-[11px] text-[#526879]">
                  ({activeBox.x.toFixed(3)}, {activeBox.y.toFixed(3)}, {activeBox.w.toFixed(3)},{' '}
                  {activeBox.h.toFixed(3)})
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleSelectBox(activeBox)}
                  className="rounded-md border border-[#087F83] bg-white px-2.5 py-1 text-xs font-medium text-[#087F83] hover:bg-[#087F83]/5"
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
                    className="rounded-md bg-[#087F83] px-2.5 py-1 text-xs font-medium text-white hover:bg-[#05686D] disabled:opacity-60"
                  >
                    {sam2Busy ? 'Prompting SAM2.1…' : 'Prompt SAM2.1 from Selected Box'}
                  </button>
                )}
              </div>
            </div>
          )}

          <div className="rounded-lg border border-[#DCE5EB] bg-[#F4F7FA] p-2.5 text-xs text-[#172D3B]">
            <p className="tabular-nums">
              {filteredBoxes.length} region{filteredBoxes.length === 1 ? '' : 's'} shown
              (model <span className="font-mono">{result.modelId}</span> ·{' '}
              {result.elapsedMs.toFixed(0)} ms)
            </p>
            <p className="mt-0.5 text-[11px] text-[#526879]">
              Click any detected box to use it as the ROI or prompt SAM2.1 refinement, then adjust in the ROI editor if needed. Manual hard-coral confirmation remains mandatory.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}
