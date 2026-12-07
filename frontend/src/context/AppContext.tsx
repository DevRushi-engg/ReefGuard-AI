import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { ApiError, fetchCapabilities, fetchHealth, fetchRegions } from '../lib/api';
import { useAuth } from './AuthContext';
import type { CapabilityInfo, HealthResponse, RegionSummary } from '../types/api';

interface AppContextValue {
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: ApiError | null;
  capabilities: Record<string, CapabilityInfo>;
  regions: RegionSummary[];
  regionsLoading: boolean;
  regionsError: ApiError | null;
  selectedRegionId: string;
  setSelectedRegionId: (regionId: string) => void;
  selectedRegion: RegionSummary | null;
  reloadSystemState: () => void;
}

const AppContext = createContext<AppContextValue | undefined>(undefined);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const { isAuthenticated, token } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();
  const urlRegion = searchParams.get('region');

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<ApiError | null>(null);
  const [fetchedCapabilities, setFetchedCapabilities] = useState<Record<string, CapabilityInfo>>(
    {},
  );

  const [regions, setRegions] = useState<RegionSummary[]>([]);
  const [regionsLoading, setRegionsLoading] = useState(false);
  const [regionsError, setRegionsError] = useState<ApiError | null>(null);

  const [localRegionId, setLocalRegionId] = useState<string>(urlRegion ?? '');
  const [reloadNonce, setReloadNonce] = useState(0);

  const reloadSystemState = useCallback(() => {
    setReloadNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setHealthLoading(true);

    fetchHealth(controller.signal)
      .then((res) => {
        setHealth(res);
        setHealthError(null);
        if (res.capabilities) {
          setFetchedCapabilities((prev) =>
            Object.keys(prev).length > 0 ? prev : res.capabilities ?? {},
          );
        }
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setHealthError(
          err instanceof ApiError
            ? err
            : new ApiError({ status: 0, code: 'NETWORK_ERROR', message: (err as Error).message }),
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) setHealthLoading(false);
      });

    return () => controller.abort();
  }, [reloadNonce]);

  useEffect(() => {
    if (!isAuthenticated || !token) {
      setFetchedCapabilities({});
      setRegions([]);
      setRegionsError(null);
      setRegionsLoading(false);
      return;
    }

    const controller = new AbortController();
    setRegionsLoading(true);
    setRegionsError(null);

    if (typeof fetchCapabilities === 'function') {
      fetchCapabilities(controller.signal)
        .then((res) => {
          if (res?.capabilities) {
            setFetchedCapabilities(res.capabilities);
          }
        })
        .catch(() => {
          // Capabilities fall back cleanly to health.capabilities or {} without blocking UI.
        });
    }

    fetchRegions(controller.signal)
      .then((res) => {
        setRegions(res.regions);
        setRegionsError(null);
      })
      .catch((err) => {
        if ((err as Error).name === 'AbortError') return;
        setRegionsError(
          err instanceof ApiError
            ? err
            : new ApiError({ status: 0, code: 'NETWORK_ERROR', message: (err as Error).message }),
        );
      })
      .finally(() => {
        if (!controller.signal.aborted) setRegionsLoading(false);
      });

    return () => controller.abort();
  }, [isAuthenticated, token, reloadNonce]);

  useEffect(() => {
    if (urlRegion && urlRegion !== localRegionId) {
      setLocalRegionId(urlRegion);
    }
  }, [urlRegion, localRegionId]);

  const effectiveRegionId = useMemo(() => {
    if (regions.length === 0) return localRegionId;
    if (urlRegion && regions.some((r) => r.id === urlRegion)) return urlRegion;
    if (localRegionId && regions.some((r) => r.id === localRegionId)) return localRegionId;
    return regions[0].id;
  }, [regions, urlRegion, localRegionId]);

  const setSelectedRegionId = useCallback(
    (regionId: string) => {
      setLocalRegionId(regionId);
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          if (regionId) {
            next.set('region', regionId);
          } else {
            next.delete('region');
          }
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const selectedRegion = useMemo(
    () => regions.find((r) => r.id === effectiveRegionId) ?? null,
    [regions, effectiveRegionId],
  );

  const capabilities = useMemo(
    () =>
      Object.keys(fetchedCapabilities).length > 0
        ? fetchedCapabilities
        : health?.capabilities ?? {},
    [fetchedCapabilities, health],
  );

  const value = useMemo<AppContextValue>(
    () => ({
      health,
      healthLoading,
      healthError,
      capabilities,
      regions,
      regionsLoading,
      regionsError,
      selectedRegionId: effectiveRegionId,
      setSelectedRegionId,
      selectedRegion,
      reloadSystemState,
    }),
    [
      health,
      healthLoading,
      healthError,
      capabilities,
      regions,
      regionsLoading,
      regionsError,
      effectiveRegionId,
      setSelectedRegionId,
      selectedRegion,
      reloadSystemState,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useAppContext(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) {
    throw new Error('useAppContext must be used inside AppProvider');
  }
  return ctx;
}
