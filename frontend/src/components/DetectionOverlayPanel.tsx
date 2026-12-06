import { useState } from 'react';
import { ScanSearch } from 'lucide-react';
import { buildApiUrl } from '../lib/api';
import {
  detectUploadCoral,
  type DetectionBox,
  type DetectionResponse,
} from '../lib/v03_detection_taxonomy';
import type { RoiBox } from '../types/api';

interface DetectionOverlayPanelProps {
  uploadId: string;
  previewUrl: string;
  enabled: boolean;
  preprocessId?: string | null;
  result: DetectionResponse | null;
  onResultChange: (next: DetectionResponse | null) => void;
  onSelectBoxAsRoi: (roi: RoiBox, box: DetectionBox) => void;
}

export function DetectionOverlayPanel({
  uploadId,
  previewUrl,
  enabled,
  preprocessId = null,
  result,
  onResultChange,
  onSelectBoxAsRoi,
}: DetectionOverlayPanelProps) {
  const [minConfidence, setMinConfidence] = useState<number>(0.25);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!enabled) {
    return null;
  }

  const filteredBoxes = (result?.boxes ?? []).filter(
    (b) => b.confidence >= minConfidence,
  );

  const handleRunDetect = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await detectUploadCoral(uploadId, {
        confidenceThreshold: minConfidence,
        preprocessId,
      });
      onResultChange(resp);
      setSelectedId(resp.boxes[0]?.id ?? null);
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
      className="rounded-xl border border-[#DCE5EB] bg-white p-4 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ScanSearch className="h-4 w-4 text-[#087F83]" aria-hidden="true" />
          <h3 className="text-sm font-semibold text-[#172D3B]">
            Coral Region Detection (Experimental Localization)
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-[#526879]">
            <span>Min confidence: {minConfidence.toFixed(2)}</span>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={minConfidence}
              onChange={(e) => setMinConfidence(Number(e.target.value))}
              className="accent-[#087F83]"
            />
          </label>
          <button
            type="button"
            disabled={busy}
            onClick={handleRunDetect}
            className="rounded-md bg-[#102D43] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#173E5C] disabled:opacity-60"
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
            <img
              src={buildApiUrl(previewUrl)}
              alt="Coral detection base preview"
              className="block max-h-80 w-auto max-w-full object-contain"
              draggable={false}
            />
            {filteredBoxes.map((box) => {
              const isSelected = box.id === selectedId;
              return (
                <button
                  key={box.id}
                  type="button"
                  onClick={() => {
                    setSelectedId(box.id);
                    onSelectBoxAsRoi(
                      { x: box.x, y: box.y, w: box.w, h: box.h },
                      box,
                    );
                  }}
                  style={{
                    left: `${box.x * 100}%`,
                    top: `${box.y * 100}%`,
                    width: `${box.w * 100}%`,
                    height: `${box.h * 100}%`,
                  }}
                  title={`${box.label} (${(box.confidence * 100).toFixed(1)}%) — click to use as ROI`}
                  className={`absolute border-2 text-left transition-colors ${
                    isSelected
                      ? 'border-amber-400 bg-amber-400/20'
                      : 'border-[#087F83] bg-[#087F83]/10 hover:bg-[#087F83]/20'
                  }`}
                >
                  <span className="inline-block bg-[#102D43]/85 px-1 text-[10px] font-mono text-white">
                    {box.label} {(box.confidence * 100).toFixed(0)}%
                  </span>
                </button>
              );
            })}
          </div>

          <div className="rounded-lg border border-[#DCE5EB] bg-[#F4F7FA] p-2.5 text-xs text-[#172D3B]">
            <p className="tabular-nums">
              {filteredBoxes.length} region{filteredBoxes.length === 1 ? '' : 's'} shown
              (model <span className="font-mono">{result.modelId}</span> ·{' '}
              {result.elapsedMs.toFixed(0)} ms)
            </p>
            <p className="mt-0.5 text-[11px] text-[#526879]">
              Click any detected box to populate the ROI editor (and optionally refine with SAM2). Manual hard-coral confirmation remains mandatory.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}
