import type { RoiBox } from '../types/api';

export const MIN_ROI_SIDE_PX = 64;

export interface PixelBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  cropWidth: number;
  cropHeight: number;
  valid: boolean;
  error: string | null;
}

/**
 * Deterministic normalized [0,1] ROI to pixel conversion matching
 * backend/app/services/image_validation.py::roi_to_pixel_box 1:1.
 */
export function roiToPixelBox(roi: RoiBox, width: number, height: number): PixelBox {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return {
      x0: 0,
      y0: 0,
      x1: 0,
      y1: 0,
      cropWidth: 0,
      cropHeight: 0,
      valid: false,
      error: 'Image dimensions must be positive integers.',
    };
  }

  for (const [name, val] of [
    ['x', roi.x],
    ['y', roi.y],
    ['w', roi.w],
    ['h', roi.h],
  ] as const) {
    if (!Number.isFinite(val)) {
      return {
        x0: 0,
        y0: 0,
        x1: 0,
        y1: 0,
        cropWidth: 0,
        cropHeight: 0,
        valid: false,
        error: `ROI ${name} must be a finite number.`,
      };
    }
  }

  if (roi.x < 0 || roi.x >= 1) {
    return {
      x0: 0,
      y0: 0,
      x1: 0,
      y1: 0,
      cropWidth: 0,
      cropHeight: 0,
      valid: false,
      error: 'ROI x must be in [0, 1).',
    };
  }
  if (roi.y < 0 || roi.y >= 1) {
    return {
      x0: 0,
      y0: 0,
      x1: 0,
      y1: 0,
      cropWidth: 0,
      cropHeight: 0,
      valid: false,
      error: 'ROI y must be in [0, 1).',
    };
  }
  if (roi.w <= 0 || roi.h <= 0) {
    return {
      x0: 0,
      y0: 0,
      x1: 0,
      y1: 0,
      cropWidth: 0,
      cropHeight: 0,
      valid: false,
      error: 'ROI width and height must be greater than 0.',
    };
  }
  if (roi.x + roi.w > 1 + 1e-6) {
    return {
      x0: 0,
      y0: 0,
      x1: 0,
      y1: 0,
      cropWidth: 0,
      cropHeight: 0,
      valid: false,
      error: 'ROI x + w cannot exceed 1.0.',
    };
  }
  if (roi.y + roi.h > 1 + 1e-6) {
    return {
      x0: 0,
      y0: 0,
      x1: 0,
      y1: 0,
      cropWidth: 0,
      cropHeight: 0,
      valid: false,
      error: 'ROI y + h cannot exceed 1.0.',
    };
  }

  const x0 = Math.max(0, Math.floor(roi.x * width));
  const y0 = Math.max(0, Math.floor(roi.y * height));
  const x1 = Math.min(width, Math.ceil((roi.x + roi.w) * width));
  const y1 = Math.min(height, Math.ceil((roi.y + roi.h) * height));
  const cropWidth = Math.max(0, x1 - x0);
  const cropHeight = Math.max(0, y1 - y0);

  if (cropWidth < MIN_ROI_SIDE_PX || cropHeight < MIN_ROI_SIDE_PX) {
    return {
      x0,
      y0,
      x1,
      y1,
      cropWidth,
      cropHeight,
      valid: false,
      error: `Selected crop region resolves to ${cropWidth}×${cropHeight} px; minimum required is ${MIN_ROI_SIDE_PX}×${MIN_ROI_SIDE_PX} px.`,
    };
  }

  return {
    x0,
    y0,
    x1,
    y1,
    cropWidth,
    cropHeight,
    valid: true,
    error: null,
  };
}

const ROI_SCALE = 10000;
const MIN_ROI_TICKS = 100; // 0.01
const MAX_ORIGIN_TICKS = ROI_SCALE - MIN_ROI_TICKS; // 9900 (0.99)

export function clampRoiBox(roi: RoiBox): RoiBox {
  const rawX = Number.isFinite(roi.x) ? roi.x : 0;
  const rawY = Number.isFinite(roi.y) ? roi.y : 0;
  const xTicks = Math.min(MAX_ORIGIN_TICKS, Math.max(0, Math.round(rawX * ROI_SCALE)));
  const yTicks = Math.min(MAX_ORIGIN_TICKS, Math.max(0, Math.round(rawY * ROI_SCALE)));

  const maxWTicks = ROI_SCALE - xTicks;
  const maxHTicks = ROI_SCALE - yTicks;

  const rawWTicks = Number.isFinite(roi.w) ? Math.round(roi.w * ROI_SCALE) : maxWTicks;
  const rawHTicks = Number.isFinite(roi.h) ? Math.round(roi.h * ROI_SCALE) : maxHTicks;

  const wTicks = Math.min(maxWTicks, Math.max(MIN_ROI_TICKS, rawWTicks));
  const hTicks = Math.min(maxHTicks, Math.max(MIN_ROI_TICKS, rawHTicks));

  return {
    x: xTicks / ROI_SCALE,
    y: yTicks / ROI_SCALE,
    w: wTicks / ROI_SCALE,
    h: hTicks / ROI_SCALE,
  };
}
