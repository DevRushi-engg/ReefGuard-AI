import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Crop, Maximize2 } from 'lucide-react';
import { clampRoiBox, roiToPixelBox } from '../lib/roi';
import type { RoiBox } from '../types/api';
import { AuthorizedImage } from './AuthorizedImage';

interface RoiCropEditorProps {
  previewUrl: string;
  imageWidth: number;
  imageHeight: number;
  roi: RoiBox;
  onChange: (next: RoiBox) => void;
  overlayUrl?: string | null;
  overlayAlt?: string;
  showOverlay?: boolean;
}

type DragMode = 'move' | 'resize' | null;

export function RoiCropEditor({
  previewUrl,
  imageWidth,
  imageHeight,
  roi,
  onChange,
  overlayUrl,
  overlayAlt = 'Experimental hard-coral mask overlay',
  showOverlay = false,
}: RoiCropEditorProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const loadedImgRef = useRef<HTMLImageElement | null>(null);

  const [imgLoaded, setImgLoaded] = useState(false);
  const [dragMode, setDragMode] = useState<DragMode>(null);
  const [editingField, setEditingField] = useState<{ key: keyof RoiBox; text: string } | null>(
    null,
  );
  const dragStartRef = useRef<{
    clientX: number;
    clientY: number;
    startRoi: RoiBox;
  } | null>(null);
  const activeCaptureRef = useRef<{ el: HTMLElement; pointerId: number } | null>(null);

  const pixelBox = useMemo(
    () => roiToPixelBox(roi, imageWidth, imageHeight),
    [roi, imageWidth, imageHeight],
  );

  // Draw pixel-exact preview onto canvas matching backend floor/ceil math
  useEffect(() => {
    const canvas = canvasRef.current;
    const img = loadedImgRef.current;
    if (!canvas || !img || !imgLoaded) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const targetSize = 224;
    canvas.width = targetSize;
    canvas.height = targetSize;
    ctx.clearRect(0, 0, targetSize, targetSize);

    if (pixelBox.cropWidth <= 0 || pixelBox.cropHeight <= 0) return;

    ctx.fillStyle = '#F4F7FA';
    ctx.fillRect(0, 0, targetSize, targetSize);

    const scale = Math.min(targetSize / pixelBox.cropWidth, targetSize / pixelBox.cropHeight);
    const drawW = pixelBox.cropWidth * scale;
    const drawH = pixelBox.cropHeight * scale;
    const dx = (targetSize - drawW) / 2;
    const dy = (targetSize - drawH) / 2;

    ctx.drawImage(
      img,
      pixelBox.x0,
      pixelBox.y0,
      pixelBox.cropWidth,
      pixelBox.cropHeight,
      dx,
      dy,
      drawW,
      drawH,
    );
  }, [imgLoaded, pixelBox]);

  const startDrag = (mode: DragMode, e: React.PointerEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setEditingField(null);
    const el = e.currentTarget as HTMLElement;
    if (typeof el.setPointerCapture === 'function') {
      try {
        el.setPointerCapture(e.pointerId);
        activeCaptureRef.current = { el, pointerId: e.pointerId };
      } catch {
        activeCaptureRef.current = null;
      }
    }
    setDragMode(mode);
    dragStartRef.current = {
      clientX: e.clientX,
      clientY: e.clientY,
      startRoi: roi,
    };
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!dragMode || !dragStartRef.current || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dxNorm = (e.clientX - dragStartRef.current.clientX) / rect.width;
    const dyNorm = (e.clientY - dragStartRef.current.clientY) / rect.height;
    const start = dragStartRef.current.startRoi;

    if (dragMode === 'move') {
      const nextX = Math.min(1 - start.w, Math.max(0, start.x + dxNorm));
      const nextY = Math.min(1 - start.h, Math.max(0, start.y + dyNorm));
      onChange(
        clampRoiBox({
          x: nextX,
          y: nextY,
          w: start.w,
          h: start.h,
        }),
      );
    } else if (dragMode === 'resize') {
      const minW = Math.min(1, 64 / Math.max(1, imageWidth));
      const minH = Math.min(1, 64 / Math.max(1, imageHeight));
      const nextW = Math.min(1 - start.x, Math.max(minW, start.w + dxNorm));
      const nextH = Math.min(1 - start.y, Math.max(minH, start.h + dyNorm));
      onChange(
        clampRoiBox({
          x: start.x,
          y: start.y,
          w: nextW,
          h: nextH,
        }),
      );
    }
  };

  const endDrag = () => {
    const cap = activeCaptureRef.current;
    if (cap && typeof cap.el.releasePointerCapture === 'function') {
      try {
        if (typeof cap.el.hasPointerCapture !== 'function' || cap.el.hasPointerCapture(cap.pointerId)) {
          cap.el.releasePointerCapture(cap.pointerId);
        }
      } catch {
        // Ignore if capture already released
      }
    }
    activeCaptureRef.current = null;
    setDragMode(null);
    dragStartRef.current = null;
  };

  useEffect(() => {
    if (!dragMode) return;
    window.addEventListener('blur', endDrag);
    return () => window.removeEventListener('blur', endDrag);
  }, [dragMode]);

  const handleMoveKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    const step = e.shiftKey ? 0.1 : 0.02;
    let nextX = roi.x;
    let nextY = roi.y;
    if (e.key === 'ArrowLeft') nextX = Math.max(0, roi.x - step);
    else if (e.key === 'ArrowRight') nextX = Math.min(1 - roi.w, roi.x + step);
    else if (e.key === 'ArrowUp') nextY = Math.max(0, roi.y - step);
    else if (e.key === 'ArrowDown') nextY = Math.min(1 - roi.h, roi.y + step);
    else return;
    e.preventDefault();
    setEditingField(null);
    onChange(clampRoiBox({ ...roi, x: nextX, y: nextY }));
  };

  const handleResizeKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    const step = e.shiftKey ? 0.1 : 0.02;
    const minW = Math.min(1, 64 / Math.max(1, imageWidth));
    const minH = Math.min(1, 64 / Math.max(1, imageHeight));
    let nextW = roi.w;
    let nextH = roi.h;
    if (e.key === 'ArrowLeft') nextW = Math.max(minW, roi.w - step);
    else if (e.key === 'ArrowRight') nextW = Math.min(1 - roi.x, Math.max(minW, roi.w + step));
    else if (e.key === 'ArrowUp') nextH = Math.max(minH, roi.h - step);
    else if (e.key === 'ArrowDown') nextH = Math.min(1 - roi.y, Math.max(minH, roi.h + step));
    else return;
    e.preventDefault();
    e.stopPropagation();
    setEditingField(null);
    onChange(clampRoiBox({ ...roi, w: nextW, h: nextH }));
  };

  const commitFieldValue = (key: keyof RoiBox, raw: string) => {
    const trimmed = raw.trim();
    if (trimmed === '') return;
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return;
    onChange(clampRoiBox({ ...roi, [key]: parsed }));
  };

  const handleFieldFocus = (key: keyof RoiBox) => {
    setEditingField({ key, text: String(roi[key]) });
  };

  const handleFieldChange = (key: keyof RoiBox, raw: string) => {
    setEditingField({ key, text: raw });
    const trimmed = raw.trim();
    if (trimmed === '' || trimmed.endsWith('.') || trimmed === '-') return;
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return;
    const min = key === 'w' || key === 'h' ? 0.01 : 0;
    const max = key === 'x' || key === 'y' ? 0.99 : 1;
    if (parsed < min || parsed > max) return;
    onChange(clampRoiBox({ ...roi, [key]: parsed }));
  };

  const handleFieldBlur = (key: keyof RoiBox) => {
    if (editingField?.key === key) {
      commitFieldValue(key, editingField.text);
      setEditingField(null);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
          Drag the teal region or resize handle to select a hard-coral patch (minimum 64×64 px).
        </p>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              setEditingField(null);
              onChange({ x: 0.15, y: 0.15, w: 0.7, h: 0.7 });
            }}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)]"
          >
            <Crop className="h-3.5 w-3.5" aria-hidden="true" />
            Center 70%
          </button>
          <button
            type="button"
            onClick={() => {
              setEditingField(null);
              onChange({ x: 0, y: 0, w: 1, h: 1 });
            }}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)]"
          >
            <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
            Full image
          </button>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-12">
        {/* Interactive crop canvas */}
        <div className="min-w-0 lg:col-span-8">
          <div
            ref={containerRef}
            onPointerMove={handlePointerMove}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            onLostPointerCapture={endDrag}
            className="relative inline-block max-w-full touch-none select-none overflow-hidden rounded-lg bg-slate-900/5"
          >
            <AuthorizedImage
              ref={(el) => {
                loadedImgRef.current = el;
              }}
              src={previewUrl}
              alt="Uploaded oriented coral reef preview for ROI selection"
              onLoad={() => setImgLoaded(true)}
              className="block max-h-[420px] w-auto max-w-full object-contain"
              draggable={false}
            />

            {showOverlay && overlayUrl && (
              <AuthorizedImage
                src={overlayUrl}
                alt={overlayAlt}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                draggable={false}
              />
            )}

            {/* Non-focusable ROI group with sibling keyboard-accessible Move and Resize controls */}
            <div
              role="group"
              aria-roledescription="ROI selection"
              aria-label="Selected crop rectangle"
              style={{
                left: `${roi.x * 100}%`,
                top: `${roi.y * 100}%`,
                width: `${roi.w * 100}%`,
                height: `${roi.h * 100}%`,
                boxShadow: '0 0 0 9999px rgba(16, 45, 67, 0.48)',
              }}
              className="absolute touch-none border-2 border-[var(--rg-primary,#087F83)] bg-transparent"
            >
              <button
                type="button"
                aria-label="Move crop region. Use arrow keys to nudge position, or drag."
                onKeyDown={handleMoveKeyDown}
                onPointerDown={(e) => startDrag('move', e)}
                onPointerCancel={endDrag}
                onLostPointerCapture={endDrag}
                className="absolute inset-0 touch-none cursor-move bg-transparent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-white"
              />
              <span className="pointer-events-none absolute left-1 top-1 rounded bg-[var(--rg-sidebar,#102D43)]/90 px-1.5 py-0.5 font-mono text-xs text-white tabular-nums">
                {pixelBox.cropWidth}×{pixelBox.cropHeight} px
              </span>
              <button
                type="button"
                aria-label="Resize crop region"
                onKeyDown={handleResizeKeyDown}
                onPointerDown={(e) => startDrag('resize', e)}
                onPointerCancel={endDrag}
                onLostPointerCapture={endDrag}
                className="absolute bottom-0.5 right-0.5 z-10 flex h-7 w-7 touch-none cursor-nwse-resize items-center justify-center rounded-md border-2 border-white bg-[var(--rg-primary,#087F83)] shadow-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white"
              >
                <span aria-hidden="true" className="h-2.5 w-2.5 border-b-2 border-r-2 border-white" />
              </button>
            </div>
          </div>
        </div>

        {/* Exact pixel preview + numeric controls */}
        <div className="min-w-0 space-y-4 lg:col-span-4">
          <div className="rounded-lg bg-[var(--rg-surface-muted,#EDF2F6)] p-3.5">
            <div className="mb-2 text-xs font-semibold text-[var(--rg-text,#172D3B)]">
              Server-aligned crop preview
            </div>
            <div className="flex justify-center rounded-md bg-[var(--rg-panel,#FFFFFF)] p-2">
              <canvas
                ref={canvasRef}
                width={224}
                height={224}
                aria-label="Real-time preview of cropped hard-coral patch"
                className="h-40 w-40 rounded object-contain"
              />
            </div>
            <div className="mt-2.5 space-y-1 text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
              <p>
                Pixel box:{' '}
                <span className="font-mono text-[var(--rg-text,#172D3B)]">
                  ({pixelBox.x0}, {pixelBox.y0}) → ({pixelBox.x1}, {pixelBox.y1})
                </span>
              </p>
              <p>
                Crop dimensions:{' '}
                <span
                  className={`font-mono font-semibold ${
                    pixelBox.valid
                      ? 'text-[var(--rg-healthy,#16734B)]'
                      : 'text-[var(--rg-alert,#AD3737)]'
                  }`}
                >
                  {pixelBox.cropWidth} × {pixelBox.cropHeight} px
                </span>
              </p>
            </div>
            {!pixelBox.valid && pixelBox.error && (
              <p role="alert" className="mt-2 text-xs font-medium text-[var(--rg-alert,#AD3737)]">
                {pixelBox.error}
              </p>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            {(
              [
                ['x', 'ROI X (0..1)'],
                ['y', 'ROI Y (0..1)'],
                ['w', 'Width (0..1)'],
                ['h', 'Height (0..1)'],
              ] as const
            ).map(([key, label]) => (
              <label
                key={key}
                className="block text-xs font-medium text-[var(--rg-secondary,#526879)]"
              >
                <span>{label}</span>
                <input
                  type="number"
                  min={key === 'w' || key === 'h' ? 0.01 : 0}
                  max={1}
                  step={0.01}
                  value={editingField?.key === key ? editingField.text : String(roi[key])}
                  onFocus={() => handleFieldFocus(key)}
                  onChange={(e) => handleFieldChange(key, e.target.value)}
                  onBlur={() => handleFieldBlur(key)}
                  className="mt-1 min-h-[36px] w-full rounded-md border border-[var(--rg-border-strong,#B8C7D3)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1.5 font-mono text-xs text-[var(--rg-text,#172D3B)] tabular-nums"
                />
              </label>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
