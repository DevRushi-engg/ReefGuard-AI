import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ErrorAlert } from '../components/ErrorAlert';
import { LeafletStationMap } from '../components/LeafletStationMap';
import { ProvenanceFootnote } from '../components/ProvenanceFootnote';
import { AlertCodeBadge, ClimateStatusBadge } from '../components/StatusBadge';
import { useAppContext } from '../context/AppContext';
import { ApiError, fetchRegionClimate } from '../lib/api';
import { formatNumber, formatUtcTimestamp } from '../lib/noaa';
import type { ClimateResult } from '../types/api';

export function MapPage() {
  const { regions, selectedRegionId, setSelectedRegionId, selectedRegion, regionsError, reloadSystemState } =
    useAppContext();

  const [climateByRegion, setClimateByRegion] = useState<Record<string, ClimateResult | undefined>>({});
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  useEffect(() => {
    if (regions.length === 0) return;
    const controller = new AbortController();
    setError(null);

    Promise.all(
      regions.map((r) =>
        fetchRegionClimate(r.id, { days: 1, signal: controller.signal })
          .then((res) => [r.id, res] as const)
          .catch((err) => {
            if ((err as Error).name === 'AbortError') throw err;
            return [r.id, undefined, err] as const;
          }),
      ),
    )
      .then((results) => {
        if (controller.signal.aborted) return;
        const map: Record<string, ClimateResult | undefined> = {};
        for (const item of results) {
          map[item[0]] = item[1];
          if (item[2] && !error) {
            setError(item[2] instanceof Error ? item[2] : new Error('Climate load error.'));
          }
        }
        setClimateByRegion(map);
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setError(err instanceof Error ? err : new Error('Failed to load station climate.'));
      });

    return () => controller.abort();
  }, [regions, reloadTick]);

  const activeClimate = selectedRegionId ? climateByRegion[selectedRegionId] : undefined;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-balance text-2xl font-semibold text-[var(--rg-text,#172D3B)]">
            Reef Virtual Station Map
          </h1>
          <p className="mt-1 max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
            Allowlisted NOAA Coral Reef Watch 5 km virtual stations. Coordinates are parsed directly
            from upstream station headers.
          </p>
        </div>
        <Link
          to="/climate"
          className="inline-flex min-h-[36px] items-center rounded-md bg-[var(--rg-primary-ink,#066D70)] px-3.5 py-2 text-sm font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)]"
        >
          Open Climate Monitor
        </Link>
      </div>

      {regionsError && (
        <ErrorAlert title="Failed to load regions" error={regionsError} onRetry={reloadSystemState} />
      )}
      {error && (
        <ErrorAlert
          title="Could not load station cache summaries"
          error={error}
          onRetry={() => setReloadTick((t) => t + 1)}
        />
      )}

      <div className="grid gap-6 lg:grid-cols-12">
        <section className="min-w-0 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 lg:col-span-8">
          <LeafletStationMap
            regions={regions}
            climateByRegion={climateByRegion}
            selectedRegionId={selectedRegionId}
            onSelectRegion={setSelectedRegionId}
            heightClass="h-[460px]"
          />
          <ProvenanceFootnote
            sourceLabel="OpenStreetMap contributors + NOAA CRW Virtual Station Headers"
            sourceUrl={selectedRegion?.sourceUrl}
          />
        </section>

        <aside className="min-w-0 space-y-4 rounded-xl border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] p-4 sm:p-5 lg:col-span-4">
          <h2 className="text-balance text-base font-semibold text-[var(--rg-text,#172D3B)]">
            Selected Station Detail
          </h2>

          {!selectedRegion ? (
            <p className="max-w-[72ch] text-sm text-[var(--rg-secondary,#526879)]">
              Select a station marker or table row.
            </p>
          ) : (
            <div className="space-y-4">
              <div>
                <div className="text-lg font-semibold text-[var(--rg-text,#172D3B)]">
                  {selectedRegion.name}
                </div>
                <p className="font-mono text-xs text-[var(--rg-secondary,#526879)] tabular-nums">
                  ID: {selectedRegion.id} · Coords:{' '}
                  {selectedRegion.marker
                    ? `${selectedRegion.marker.lat.toFixed(3)}, ${selectedRegion.marker.lon.toFixed(3)}`
                    : 'Not yet populated'}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <ClimateStatusBadge
                  status={activeClimate?.status ?? selectedRegion.status}
                  delayed={activeClimate?.delayed}
                />
                <AlertCodeBadge
                  code={activeClimate?.latest?.alert_code}
                  label={activeClimate?.latestAlertLabel}
                />
              </div>

              <dl className="grid grid-cols-2 gap-3 rounded-lg bg-[var(--rg-bg,#F4F7FA)] p-3 text-xs tabular-nums">
                <div>
                  <dt className="text-[var(--rg-secondary,#526879)]">Observation Date</dt>
                  <dd className="mt-0.5 font-semibold text-[var(--rg-text,#172D3B)]">
                    {activeClimate?.observationDate ?? selectedRegion.latestObservationDate ?? '—'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[var(--rg-secondary,#526879)]">Fetched At</dt>
                  <dd className="mt-0.5 text-[var(--rg-text,#172D3B)]">
                    {formatUtcTimestamp(activeClimate?.fetchedAt ?? selectedRegion.fetchedAt)}
                  </dd>
                </div>
                <div>
                  <dt className="text-[var(--rg-secondary,#526879)]">SST (90th HS)</dt>
                  <dd className="mt-0.5 font-semibold text-[var(--rg-text,#172D3B)]">
                    {activeClimate?.latest ? `${formatNumber(activeClimate.latest.sst_c, 2)} °C` : '—'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[var(--rg-secondary,#526879)]">SST Anomaly</dt>
                  <dd className="mt-0.5 font-semibold text-[var(--rg-text,#172D3B)]">
                    {activeClimate?.latest?.anomaly_c !== null &&
                    activeClimate?.latest?.anomaly_c !== undefined
                      ? `${activeClimate.latest.anomaly_c >= 0 ? '+' : ''}${formatNumber(
                          activeClimate.latest.anomaly_c,
                          2,
                        )} °C`
                      : '—'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[var(--rg-secondary,#526879)]">HotSpot (&gt;0)</dt>
                  <dd className="mt-0.5 font-semibold text-[var(--rg-text,#172D3B)]">
                    {activeClimate?.latest
                      ? `${formatNumber(activeClimate.latest.hotspot_c, 2)} °C`
                      : '—'}
                  </dd>
                </div>
                <div>
                  <dt className="text-[var(--rg-secondary,#526879)]">DHW</dt>
                  <dd className="mt-0.5 font-semibold text-[var(--rg-text,#172D3B)]">
                    {activeClimate?.latest
                      ? `${formatNumber(activeClimate.latest.dhw_c_weeks, 2)} °C-weeks`
                      : '—'}
                  </dd>
                </div>
              </dl>

              <p className="max-w-[72ch] text-xs leading-relaxed text-[var(--rg-secondary,#526879)]">
                Note: Virtual station markers represent 5 km satellite monitoring grid cells, not
                direct reef colony boundaries or inferred upload locations.
              </p>

              <div className="flex flex-wrap gap-2">
                <Link
                  to={`/climate?region=${encodeURIComponent(selectedRegion.id)}`}
                  className="inline-flex min-h-[32px] items-center rounded-md bg-[var(--rg-primary-ink,#066D70)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[var(--rg-primary-hover,#05585B)]"
                >
                  Inspect time series
                </Link>
                <a
                  href={selectedRegion.sourceUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex min-h-[32px] items-center rounded-md border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-3 py-1.5 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:bg-[var(--rg-bg,#F4F7FA)]"
                >
                  NOAA station .txt
                </a>
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
