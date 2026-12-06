"""Schemas for experimental PyTorch LSTM SST forecasting (v0.3 Phase 2)."""
from __future__ import annotations

from typing import Literal

from app.schemas.common import CamelModel


class SstHorizonPrediction(CamelModel):
    horizon_days: int
    target_date: str
    predicted_sst_c: float
    delta_from_latest_c: float


class SstBaselineMetrics(CamelModel):
    mae_c: float
    rmse_c: float


class SstHorizonBenchmark(CamelModel):
    horizon_days: int
    n_test_windows: int
    lstm: SstBaselineMetrics
    persistence: SstBaselineMetrics
    train_doy_climatology: SstBaselineMetrics
    lstm_beats_persistence: bool
    lstm_beats_climatology: bool


class SstForecastResponse(CamelModel):
    region_id: str
    station_name: str
    status: Literal["ready", "insufficient_history", "unavailable"]
    experimental: bool = True
    model_id: str
    license: str
    lookback_days_required: int = 60
    valid_consecutive_days: int
    observation_date: str | None = None
    latest_sst_c: float | None = None
    forecasts: list[SstHorizonPrediction]
    benchmarks: list[SstHorizonBenchmark] = []
    disclaimer: str
    warnings: list[str]
