import { useCallback, useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import { MapPin, Maximize2, RotateCcw, WifiOff } from 'lucide-react';
import { formatNumber, getAlertLevelMeta } from '../lib/noaa';
import type { ClimateResult, RegionSummary } from '../types/api';
import { ClimateStatusBadge } from './StatusBadge';

interface LeafletStationMapProps {
  regions: RegionSummary[];
  climateByRegion: Record<string, ClimateResult | undefined>;
  selectedRegionId: string;
  onSelectRegion: (regionId: string) => void;
  heightClass?: string;
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function LeafletStationMap({
  regions,
  climateByRegion,
  selectedRegionId,
  onSelectRegion,
  heightClass = 'h-[360px]',
}: LeafletStationMapProps) {
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const markersRef = useRef<Record<string, L.CircleMarker>>({});
  const hasFittedInitialRef = useRef(false);
  const onSelectRef = useRef(onSelectRegion);
  onSelectRef.current = onSelectRegion;

  const [tileLoadErrorCount, setTileLoadErrorCount] = useState(0);

  const regionsWithCoords = regions.filter(
    (r) => r.marker && Number.isFinite(r.marker.lat) && Number.isFinite(r.marker.lon),
  );

  const fitAllStations = useCallback(() => {
    const map = mapRef.current;
    if (!map) return;
    const pts: L.LatLngTuple[] = regionsWithCoords.map((r) => [r.marker!.lat, r.marker!.lon]);
    if (pts.length > 0) {
      map.fitBounds(pts, { padding: [40, 40], maxZoom: 6 });
    }
  }, [regionsWithCoords]);

  const resetView = useCallback(() => {
    const map = mapRef.current;
    if (!map) return;
    map.closePopup();
    onSelectRef.current('');
    const pts: L.LatLngTuple[] = regionsWithCoords.map((r) => [r.marker!.lat, r.marker!.lon]);
    if (pts.length > 0) {
      map.fitBounds(pts, { padding: [40, 40], maxZoom: 6 });
    } else {
      map.setView([14.0, 74.0], 5);
    }
  }, [regionsWithCoords]);

  useEffect(() => {
    const container = mapContainerRef.current;
    if (!container || mapRef.current) return;

    const map = L.map(container, {
      center: [14.0, 74.0],
      zoom: 5,
      scrollWheelZoom: false,
    });

    const tileLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 18,
    });

    tileLayer.on('tileerror', () => {
      setTileLoadErrorCount((c) => c + 1);
    });

    tileLayer.addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      markersRef.current = {};
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    Object.values(markersRef.current).forEach((m) => m.remove());
    markersRef.current = {};

    const bounds: L.LatLngTuple[] = [];

    for (const region of regions) {
      if (!region.marker) continue;
      const { lat, lon } = region.marker;
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue;
      bounds.push([lat, lon]);

      const climate = climateByRegion[region.id];
      const alertCode = climate?.latest?.alert_code;
      const alertMeta = getAlertLevelMeta(alertCode);
      const fillColor = alertMeta ? alertMeta.color : '#64748B';
      const isSelected = region.id === selectedRegionId;

      const marker = L.circleMarker([lat, lon], {
        radius: isSelected ? 11 : 8,
        color: isSelected ? '#102D43' : '#FFFFFF',
        weight: isSelected ? 3 : 2,
        fillColor,
        fillOpacity: 0.92,
      });

      const obsDate = climate?.observationDate ?? region.latestObservationDate ?? '—';
      const sstText = climate?.latest ? `${formatNumber(climate.latest.sst_c, 2)} °C` : '—';
      const dhwText = climate?.latest
        ? `${formatNumber(climate.latest.dhw_c_weeks, 2)} °C-weeks`
        : '—';
      const alertText =
        alertMeta !== null
          ? `Code ${alertMeta.code}: ${climate?.latestAlertLabel ?? alertMeta.label}`
          : 'No alert observation';
      const statusText = climate?.status ?? region.status;

      marker.bindPopup(
        `<div style="min-width:210px;font-family:inherit;color:#172D3B;font-size:12px;line-height:1.45;">
          <div style="font-weight:600;font-size:13px;margin-bottom:4px;">${escapeHtml(region.name)}</div>
          <div style="color:#526879;margin-bottom:6px;">Virtual station: ${lat.toFixed(3)}, ${lon.toFixed(3)}</div>
          <div><strong>Observed:</strong> ${escapeHtml(obsDate)}</div>
          <div><strong>SST:</strong> ${escapeHtml(sstText)}</div>
          <div><strong>DHW:</strong> ${escapeHtml(dhwText)}</div>
          <div><strong>Alert:</strong> ${escapeHtml(alertText)}</div>
          <div><strong>Cache status:</strong> ${escapeHtml(statusText)}</div>
        </div>`,
      );

      marker.on('click', () => {
        onSelectRef.current(region.id);
      });

      marker.addTo(map);
      markersRef.current[region.id] = marker;
    }

    if (bounds.length > 0 && !hasFittedInitialRef.current) {
      map.fitBounds(bounds, { padding: [40, 40], maxZoom: 6 });
      hasFittedInitialRef.current = true;
    }
  }, [regions, climateByRegion, selectedRegionId]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedRegionId) return;
    const marker = markersRef.current[selectedRegionId];
    if (marker) {
      marker.openPopup();
    }
  }, [selectedRegionId, regions]);

  const tilesFailed = tileLoadErrorCount >= 2;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs text-[var(--rg-secondary,#526879)]">
          Showing <strong className="text-[var(--rg-text,#172D3B)]">{regionsWithCoords.length}</strong> NOAA Coral Reef Watch virtual stations
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={fitAllStations}
            className="inline-flex min-h-[32px] items-center gap-1.5 rounded border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:border-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-ink,#066D70)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--rg-ring,#066D70)]"
          >
            <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
            Fit All Stations
          </button>
          <button
            type="button"
            onClick={resetView}
            className="inline-flex min-h-[32px] items-center gap-1.5 rounded border border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-panel,#FFFFFF)] px-2.5 py-1 text-xs font-medium text-[var(--rg-text,#172D3B)] hover:border-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-ink,#066D70)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--rg-ring,#066D70)]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset View
          </button>
        </div>
      </div>
      <div className="relative overflow-hidden rounded-lg bg-[var(--rg-bg,#F4F7FA)]">
        <div
          ref={mapContainerRef}
          className={`w-full ${heightClass}`}
          aria-label="NOAA Coral Reef Watch regional virtual station map"
        />
        {tilesFailed && (
          <div
            role="status"
            className="border-t border-[var(--rg-border,#DCE5EB)] bg-[var(--rg-attention-bg,#FDF6EC)] px-3 py-2 text-xs text-[var(--rg-attention,#A65B13)]"
          >
            <span className="inline-flex items-center gap-1.5 font-medium">
              <WifiOff className="h-3.5 w-3.5" aria-hidden="true" />
              Base map tiles could not be loaded (offline or blocked). Verified station coordinates
              and metrics remain available in the accessible station table below.
            </span>
          </div>
        )}
      </div>

      {/* Explicit legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--rg-secondary,#526879)]">
        <p className="font-medium text-[var(--rg-text,#172D3B)]">
          Regional virtual station markers, not reef health polygons.
        </p>
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--rg-healthy,#16734B)]" aria-hidden="true" />
            Code 0 (No Stress)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--rg-attention,#A65B13)]" aria-hidden="true" />
            Code 1–2 (Watch/Warning)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--rg-alert,#AD3737)]" aria-hidden="true" />
            Code 3–7 (Alert 1–5)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--rg-unknown,#64748B)]" aria-hidden="true" />
            Unverified / unavailable
          </span>
        </div>
      </div>

      {/* Accessible station table synced with map selection */}
      <div className="overflow-x-auto border-t border-[var(--rg-border,#DCE5EB)] pt-1">
        <table className="min-w-full divide-y divide-[var(--rg-border,#DCE5EB)] text-left text-xs">
          <thead className="bg-[var(--rg-bg,#F4F7FA)] text-[var(--rg-secondary,#526879)]">
            <tr>
              <th scope="col" className="px-3 py-2 font-semibold">
                Station
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                Coordinates (lat, lon)
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                Obs. Date
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                SST / DHW
              </th>
              <th scope="col" className="px-3 py-2 font-semibold">
                Status
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--rg-border,#DCE5EB)]">
            {regions.length === 0 ? (
              <tr>
                <td colSpan={5} className="px-3 py-4 text-center text-[var(--rg-secondary,#526879)]">
                  {regionsWithCoords.length === 0 ? 'No allowlisted regions loaded.' : 'Loading…'}
                </td>
              </tr>
            ) : (
              regions.map((region) => {
                const climate = climateByRegion[region.id];
                const isSelected = region.id === selectedRegionId;
                return (
                  <tr
                    key={region.id}
                    className={
                      isSelected
                        ? 'bg-[var(--rg-surface-muted,#EDF2F6)]'
                        : 'hover:bg-[var(--rg-bg,#F4F7FA)]'
                    }
                  >
                    <td className="px-3 py-2 font-medium text-[var(--rg-text,#172D3B)]">
                      <button
                        type="button"
                        onClick={() => onSelectRegion(region.id)}
                        className="inline-flex min-h-[24px] items-center gap-1.5 text-left font-medium text-[var(--rg-primary-ink,#066D70)] hover:text-[var(--rg-primary-hover,#05585B)] hover:underline"
                        aria-pressed={isSelected}
                      >
                        <MapPin className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>{region.name}</span>
                      </button>
                    </td>
                    <td className="px-3 py-2 font-mono text-[var(--rg-secondary,#526879)] tabular-nums">
                      {region.marker
                        ? `${region.marker.lat.toFixed(3)}, ${region.marker.lon.toFixed(3)}`
                        : '—'}
                    </td>
                    <td className="px-3 py-2 text-[var(--rg-text,#172D3B)] tabular-nums">
                      {climate?.observationDate ?? region.latestObservationDate ?? '—'}
                    </td>
                    <td className="px-3 py-2 text-[var(--rg-text,#172D3B)] tabular-nums">
                      {climate?.latest
                        ? `${formatNumber(climate.latest.sst_c, 2)} °C · ${formatNumber(
                            climate.latest.dhw_c_weeks,
                            2,
                          )} °C-w`
                        : '—'}
                    </td>
                    <td className="px-3 py-2">
                      <ClimateStatusBadge
                        status={climate?.status ?? region.status}
                        delayed={climate?.delayed}
                      />
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
