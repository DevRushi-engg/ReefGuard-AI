import { useState } from 'react';
import { RotateCcw, SlidersHorizontal, Sparkles } from 'lucide-react';
import {
  DEFAULT_PREPROCESS_CONFIG,
  preprocessUpload,
  type PreprocessConfig,
  type PreprocessResponse,
} from '../lib/v03_vision';
import { AuthorizedImage } from './AuthorizedImage';

interface PreprocessingPanelProps {
  uploadId: string;
  originalPreviewUrl: string;
  enabled: boolean;
  embedded?: boolean;
  result: PreprocessResponse | null;
  onResultChange: (next: PreprocessResponse | null) => void;
}

export function PreprocessingPanel({
  uploadId,
  originalPreviewUrl,
  enabled,
  embedded = false,
  result,
  onResultChange,
}: PreprocessingPanelProps) {
  const [config, setConfig] = useState<PreprocessConfig>(DEFAULT_PREPROCESS_CONFIG);
  const [compareMode, setCompareMode] = useState<'side_by_side' | 'enhanced' | 'original'>(
    'side_by_side',
  );
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  if (!enabled) {
    return null;
  }

  const handleRun = async () => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const resp = await preprocessUpload(uploadId, config);
      onResultChange(resp);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Preprocessing failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleReset = () => {
    setConfig(DEFAULT_PREPROCESS_CONFIG);
    setErrorMsg(null);
    onResultChange(null);
  };

  return (
    <section
      aria-label="OpenCV underwater visual preprocessing"
      className={
        embedded
          ? 'border-t border-[var(--rg-border,#DCE5EB)] pt-4'
          : 'rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4'
      }
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <SlidersHorizontal
            className="h-4 w-4 text-[var(--rg-primary,#087F83)]"
            aria-hidden="true"
          />
          <h3 className="text-sm font-semibold text-[var(--rg-text,#172D3B)]">
            Underwater Visual Preprocessing (OpenCV)
          </h3>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {result && (
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex min-h-[36px] items-center gap-1 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)]"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              Reset to Original
            </button>
          )}
          <button
            type="button"
            disabled={busy}
            onClick={handleRun}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md bg-[var(--rg-primary-ink,#066D70)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)] disabled:opacity-60"
          >
            <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
            {busy ? 'Enhancing…' : result ? 'Re-run Enhancement' : 'Enhance for Inspection'}
          </button>
        </div>
      </div>

      <p className="mt-1.5 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
        Visual aid only: original EXIF-stripped RGB is preserved untouched and passed to the M1
        ViT classifier (<code className="font-mono">appliedToClassifier=false</code>).
      </p>

      <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
          <span>White Balance</span>
          <select
            value={config.whiteBalance}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                whiteBalance: e.target.value as PreprocessConfig['whiteBalance'],
              }))
            }
            className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2 py-1.5 text-xs text-[var(--rg-text,#172D3B)]"
          >
            <option value="gray_world">Gray World (clamped)</option>
            <option value="shades_of_gray">Shades of Gray (p=6)</option>
            <option value="none">None</option>
          </select>
        </label>

        <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
          <span>LAB-L CLAHE Clip ({config.claheClipLimit.toFixed(1)})</span>
          <div className="mt-1 flex min-h-[36px] items-center gap-2">
            <input
              type="checkbox"
              checked={config.claheEnabled}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, claheEnabled: e.target.checked }))
              }
              aria-label="Enable LAB CLAHE"
              className="h-4 w-4 accent-[var(--rg-primary,#087F83)]"
            />
            <input
              type="range"
              min={0.5}
              max={4.0}
              step={0.1}
              disabled={!config.claheEnabled}
              value={config.claheClipLimit}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, claheClipLimit: Number(e.target.value) }))
              }
              className="w-full accent-[var(--rg-primary,#087F83)]"
            />
          </div>
        </label>

        <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
          <span>Contrast Alpha ({config.contrastAlpha.toFixed(2)})</span>
          <div className="mt-1 flex min-h-[36px] items-center">
            <input
              type="range"
              min={0.8}
              max={1.4}
              step={0.05}
              value={config.contrastAlpha}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, contrastAlpha: Number(e.target.value) }))
              }
              className="w-full accent-[var(--rg-primary,#087F83)]"
            />
          </div>
        </label>

        <label className="block text-xs font-medium text-[var(--rg-secondary,#526879)]">
          <span>Denoise ({config.denoiseMethod})</span>
          <select
            value={config.denoiseMethod}
            onChange={(e) =>
              setConfig((prev) => ({
                ...prev,
                denoiseMethod: e.target.value as PreprocessConfig['denoiseMethod'],
              }))
            }
            className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2 py-1.5 text-xs text-[var(--rg-text,#172D3B)]"
          >
            <option value="bilateral">Bilateral Filter</option>
            <option value="gaussian">Gaussian Blur</option>
            <option value="none">None</option>
          </select>
        </label>
      </div>

      {errorMsg && (
        <p role="alert" className="mt-3 text-xs font-medium text-[var(--rg-alert,#AD3737)]">
          {errorMsg}
        </p>
      )}

      {result && (
        <div className="mt-4 space-y-2 border-t border-[var(--rg-border,#DCE5EB)] pt-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 text-xs">
              {(
                [
                  ['side_by_side', 'Side by Side'],
                  ['enhanced', 'Enhanced'],
                  ['original', 'Original'],
                ] as const
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setCompareMode(mode)}
                  className={`min-h-[36px] rounded px-2.5 py-1 text-xs font-medium ${
                    compareMode === mode
                      ? 'bg-[var(--rg-sidebar,#102D43)] text-white'
                      : 'border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] text-[var(--rg-secondary,#526879)] hover:text-[var(--rg-text,#172D3B)]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
            <span className="font-mono text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
              {result.elapsedMs.toFixed(1)} ms · ID {result.preprocessId.slice(0, 8)}
            </span>
          </div>

          <div
            className={`grid gap-3 ${
              compareMode === 'side_by_side' ? 'sm:grid-cols-2' : 'grid-cols-1'
            }`}
          >
            {(compareMode === 'side_by_side' || compareMode === 'original') && (
              <figure className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-2">
                <figcaption className="mb-1 text-xs font-semibold text-[var(--rg-secondary,#526879)]">
                  Original EXIF-stripped RGB
                </figcaption>
                <AuthorizedImage
                  src={originalPreviewUrl}
                  alt="Original coral reef upload"
                  className="max-h-64 w-full rounded bg-[var(--rg-panel,#FFFFFF)] object-contain"
                />
              </figure>
            )}
            {(compareMode === 'side_by_side' || compareMode === 'enhanced') && (
              <figure className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-2">
                <figcaption className="mb-1 text-xs font-semibold text-[var(--rg-primary-ink,#066D70)]">
                  OpenCV Enhanced Preview (visual only)
                </figcaption>
                <AuthorizedImage
                  src={result.previewUrl}
                  alt="OpenCV underwater enhanced coral preview"
                  className="max-h-64 w-full rounded bg-[var(--rg-panel,#FFFFFF)] object-contain"
                />
              </figure>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
