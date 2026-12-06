import { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { RoiCropEditor } from './RoiCropEditor';
import type { RoiBox } from '../types/api';

function Harness({ initialRoi }: { initialRoi?: RoiBox }) {
  const [roi, setRoi] = useState<RoiBox>(initialRoi ?? { x: 0.1, y: 0.1, w: 0.8, h: 0.8 });
  return (
    <div>
      <RoiCropEditor
        previewUrl="/api/v1/artifacts/test"
        imageWidth={1000}
        imageHeight={1000}
        roi={roi}
        onChange={setRoi}
      />
      <output data-testid="roi-json">{JSON.stringify(roi)}</output>
    </div>
  );
}

describe('RoiCropEditor smooth numeric input editing', () => {
  it('allows clearing and typing multi-character numbers without snapping mid-edit', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    const widthInput = screen.getByLabelText('Width (0..1)') as HTMLInputElement;
    expect(widthInput.value).toBe('0.8');

    await user.clear(widthInput);
    expect(widthInput.value).toBe('');
    expect(screen.getByTestId('roi-json').textContent).toBe(
      JSON.stringify({ x: 0.1, y: 0.1, w: 0.8, h: 0.8 }),
    );

    await user.type(widthInput, '0.45');
    expect(widthInput.value).toBe('0.45');
    expect(screen.getByTestId('roi-json').textContent).toBe(
      JSON.stringify({ x: 0.1, y: 0.1, w: 0.45, h: 0.8 }),
    );
  });

  it('clamps out-of-range values via clampRoiBox on blur and preserves preset controls', async () => {
    const user = userEvent.setup();
    render(<Harness initialRoi={{ x: 0.2, y: 0.2, w: 0.5, h: 0.5 }} />);

    const xInput = screen.getByLabelText('ROI X (0..1)') as HTMLInputElement;
    await user.click(xInput);
    fireEvent.change(xInput, { target: { value: '1.5' } });
    // Stays as typed while focused, then clamps to 0.99 (and w=0.01) on blur
    expect(xInput.value).toBe('1.5');

    fireEvent.blur(xInput);
    expect(xInput.value).toBe('0.99');
    expect(screen.getByTestId('roi-json').textContent).toBe(
      JSON.stringify({ x: 0.99, y: 0.2, w: 0.01, h: 0.5 }),
    );

    // Preset controls still reset ROI cleanly
    await user.click(screen.getByRole('button', { name: /Center 70%/i }));
    expect(screen.getByTestId('roi-json').textContent).toBe(
      JSON.stringify({ x: 0.15, y: 0.15, w: 0.7, h: 0.7 }),
    );
    expect(xInput.value).toBe('0.15');
  });
});
