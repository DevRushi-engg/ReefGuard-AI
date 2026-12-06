import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { SingleMetricChart } from './ClimateCharts';
import type { ClimateRow } from '../types/api';

describe('SingleMetricChart null gap handling', () => {
  const sampleRows: ClimateRow[] = [
    { date: '2026-12-01', sst_c: 29.4, anomaly_c: 1.1, dhw_c_weeks: 0.0 },
    { date: '2026-12-02', sst_c: null, anomaly_c: null, dhw_c_weeks: null },
    { date: '2026-12-03', sst_c: 29.8, anomaly_c: 1.4, dhw_c_weeks: 0.2 },
  ];

  it('preserves null observations in accessible data table instead of substituting 0', async () => {
    const user = userEvent.setup();
    render(
      <SingleMetricChart
        title="Sea Surface Temperature"
        unit="°C"
        dataKey="sst_c"
        rows={sampleRows}
        color="#087F83"
      />,
    );

    expect(screen.getByText(/Null observations rendered as gaps \(not zero\)/i)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /View data table/i }));

    expect(screen.getByText('2026-12-02')).toBeInTheDocument();
    expect(screen.getByText('null (missing)')).toBeInTheDocument();
    expect(screen.getByText('29.400')).toBeInTheDocument();
  });

  it('shows empty state when all metric values are null', () => {
    render(
      <SingleMetricChart
        title="Degree Heating Weeks"
        unit="°C-weeks"
        dataKey="dhw_c_weeks"
        rows={[{ date: '2026-12-01', dhw_c_weeks: null }]}
        color="#A65B13"
        emptyMessage="No DHW observations."
      />,
    );

    expect(screen.getByText('No DHW observations.')).toBeInTheDocument();
  });
});
