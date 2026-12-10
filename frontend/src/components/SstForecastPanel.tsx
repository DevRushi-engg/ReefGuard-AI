import { AlertTriangle, LineChart as LineChartIcon } from 'lucide-react';
import type { SstForecastResponse } from '../lib/v03_forecast';

interface SstForecastPanelProps {
  enabled: boolean;
  forecast: SstForecastResponse | null;
  loading?: boolean;
  errorMessage?: string | null;
}

export function SstForecastPanel({
  enabled,
  forecast,
  loading = false,
  errorMessage = null,
}: SstForecastPanelProps) {
  if (!enabled) {
    return null;
  }

  return (
    <section
      aria-label="Experimental LSTM SST Forecast"
      className="rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <LineChartIcon className="h-4 w-4 text-[var(--rg-primary,#087F83)]" aria-hidden="true" />
          <h3 className="text-balance text-sm font-semibold text-[var(--rg-text,#172D3B)]">
            Experimental SST Trajectory Forecast (PyTorch LSTM)
          </h3>
        </div>
        <span className="rounded-full bg-[var(--rg-attention-bg,#FDF6EC)] px-2.5 py-0.5 text-xs font-semibold text-[var(--rg-attention,#A65B13)]">
          Experimental SST Only — Not Bleaching Prediction
        </span>
      </div>

      {loading && (
        <p className="mt-3 max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">
          Computing 7 / 14 / 30-day experimental SST trajectory from cached NOAA history…
        </p>
      )}

      {errorMessage && (
        <p role="alert" className="mt-3 max-w-[72ch] text-xs font-medium text-[var(--rg-alert,#AD3737)]">
          {errorMessage}
        </p>
      )}

      {!loading && !errorMessage && forecast && (
        <div className="mt-3 space-y-3">
          <p className="max-w-[72ch] text-xs text-[var(--rg-secondary,#526879)]">{forecast.disclaimer}</p>

          {forecast.status !== 'ready' ? (
            <div className="flex items-start gap-2 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3 text-xs text-[var(--rg-text,#172D3B)]">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
              <div>
                <p className="font-semibold">
                  Forecast {forecast.status === 'insufficient_history' ? 'Insufficient History' : 'Unavailable'}
                </p>
                <p className="mt-1 max-w-[72ch] text-[var(--rg-secondary,#526879)]">
                  Valid consecutive daily NOAA rows: {forecast.validConsecutiveDays} /{' '}
                  {forecast.lookbackDaysRequired} required. Missing calendar days are never interpolated or
                  extrapolated.
                </p>
              </div>
            </div>
          ) : (
            <div className="grid gap-3 sm:grid-cols-3">
              {forecast.forecasts.map((item) => (
                <div
                  key={item.horizonDays}
                  className="rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3"
                >
                  <div className="flex items-center justify-between text-xs text-[var(--rg-secondary,#526879)]">
                    <span className="font-semibold text-[var(--rg-sidebar,#102D43)]">+{item.horizonDays} Days</span>
                    <span className="font-mono text-xs">{item.targetDate}</span>
                  </div>
                  <p className="mt-1.5 font-mono text-lg font-bold tabular-nums text-[var(--rg-text,#172D3B)]">
                    {item.predictedSstC.toFixed(2)} °C
                  </p>
                  <p className="mt-0.5 font-mono text-xs tabular-nums text-[var(--rg-secondary,#526879)]">
                    {item.deltaFromLatestC >= 0 ? '+' : ''}
                    {item.deltaFromLatestC.toFixed(2)} °C vs latest ({forecast.latestSstC?.toFixed(2) ?? '—'} °C)
                  </p>
                </div>
              ))}
            </div>
          )}

          {forecast.benchmarks.length > 0 && (
            <div className="overflow-x-auto border-t border-[var(--rg-border,#DCE5EB)] pt-2">
              <table className="min-w-full divide-y divide-[var(--rg-border,#DCE5EB)] text-left text-xs">
                <thead className="bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)]">
                  <tr>
                    <th className="px-3 py-2 font-semibold">Horizon</th>
                    <th className="px-3 py-2 font-semibold">LSTM MAE / RMSE</th>
                    <th className="px-3 py-2 font-semibold">Persistence MAE / RMSE</th>
                    <th className="px-3 py-2 font-semibold">Train DOY Clim MAE / RMSE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--rg-border,#DCE5EB)] font-mono tabular-nums text-[var(--rg-text,#172D3B)]">
                  {forecast.benchmarks.map((b) => (
                    <tr key={b.horizonDays}>
                      <td className="px-3 py-2 font-sans font-medium">{b.horizonDays}d</td>
                      <td className="px-3 py-2">
                        {b.lstm.maeC.toFixed(3)} / {b.lstm.rmseC.toFixed(3)} °C
                      </td>
                      <td className="px-3 py-2 text-[var(--rg-secondary,#526879)]">
                        {b.persistence.maeC.toFixed(3)} / {b.persistence.rmseC.toFixed(3)} °C
                      </td>
                      <td className="px-3 py-2 text-[var(--rg-secondary,#526879)]">
                        {b.trainDoyClimatology.maeC.toFixed(3)} / {b.trainDoyClimatology.rmseC.toFixed(3)} °C
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <p className="font-mono text-xs text-[var(--rg-secondary,#526879)]">
            Model: {forecast.modelId} · License: {forecast.license} · Anchor:{' '}
            {forecast.observationDate ?? 'N/A'}
          </p>
        </div>
      )}
    </section>
  );
}
