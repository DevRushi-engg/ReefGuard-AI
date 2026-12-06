import { describe, expect, it } from 'vitest';
import { clampRoiBox, roiToPixelBox } from './roi';

describe('roiToPixelBox backend parity', () => {
  it('computes exact floor/ceil pixel bounds for normalized ROI', () => {
    // 224x224 patch with (0.1, 0.1, 0.8, 0.8)
    // floor(22.4)=22, ceil(201.6)=202 => 180x180
    const box = roiToPixelBox({ x: 0.1, y: 0.1, w: 0.8, h: 0.8 }, 224, 224);
    expect(box.valid).toBe(true);
    expect(box.x0).toBe(22);
    expect(box.y0).toBe(22);
    expect(box.x1).toBe(202);
    expect(box.y1).toBe(202);
    expect(box.cropWidth).toBe(180);
    expect(box.cropHeight).toBe(180);
  });

  it('rejects ROIs resolving to smaller than 64x64 pixels', () => {
    const box = roiToPixelBox({ x: 0, y: 0, w: 0.25, h: 0.25 }, 200, 200);
    expect(box.valid).toBe(false);
    expect(box.cropWidth).toBe(50);
    expect(box.cropHeight).toBe(50);
    expect(box.error).toContain('64×64');
  });

  it('rejects negative, zero, or out-of-bounds ROI values', () => {
    expect(roiToPixelBox({ x: -0.1, y: 0, w: 0.5, h: 0.5 }, 500, 500).valid).toBe(false);
    expect(roiToPixelBox({ x: 0, y: 0, w: 0, h: 0.5 }, 500, 500).valid).toBe(false);
    expect(roiToPixelBox({ x: 0.6, y: 0, w: 0.5, h: 0.5 }, 500, 500).valid).toBe(false);
    expect(roiToPixelBox({ x: 0, y: 0.8, w: 0.5, h: 0.3 }, 500, 500).valid).toBe(false);
  });
});

describe('clampRoiBox rounding overflow guard', () => {
  it('guarantees x + w <= 1.0 and y + h <= 1.0 for rounding boundary inputs', () => {
    const cases = [
      { x: 0.00005, y: 0, w: 1, h: 1 },
      { x: 0.00025, y: 0.00025, w: 1, h: 1 },
      { x: 0.57, y: 0.89, w: 1, h: 1 },
      { x: 0.999, y: 0.995, w: 0.05, h: 0.05 },
      { x: -0.2, y: 1.5, w: -0.5, h: 2 },
    ];

    for (const input of cases) {
      const clamped = clampRoiBox(input);
      expect(clamped.x).toBeGreaterThanOrEqual(0);
      expect(clamped.x).toBeLessThanOrEqual(0.99);
      expect(clamped.y).toBeGreaterThanOrEqual(0);
      expect(clamped.y).toBeLessThanOrEqual(0.99);
      expect(clamped.w).toBeGreaterThanOrEqual(0.01);
      expect(clamped.h).toBeGreaterThanOrEqual(0.01);
      expect(clamped.x + clamped.w).toBeLessThanOrEqual(1);
      expect(clamped.y + clamped.h).toBeLessThanOrEqual(1);

      const pixelBox = roiToPixelBox(clamped, 6400, 6400);
      expect(pixelBox.valid).toBe(true);
    }
  });

  it('produces exact 0.0001 + 0.9999 = 1.0 for { x: 0.00005, y: 0, w: 1, h: 1 }', () => {
    const clamped = clampRoiBox({ x: 0.00005, y: 0, w: 1, h: 1 });
    expect(clamped).toEqual({ x: 0.0001, y: 0, w: 0.9999, h: 1 });
    expect(roiToPixelBox(clamped, 1000, 1000).valid).toBe(true);
  });

  it('produces exact 0.0003 + 0.9997 = 1.0 for { x: 0.00025, y: 0.00025, w: 1, h: 1 }', () => {
    const clamped = clampRoiBox({ x: 0.00025, y: 0.00025, w: 1, h: 1 });
    expect(clamped).toEqual({ x: 0.0003, y: 0.0003, w: 0.9997, h: 0.9997 });
    expect(roiToPixelBox(clamped, 1000, 1000).valid).toBe(true);
  });
});
