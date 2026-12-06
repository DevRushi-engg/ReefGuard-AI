"""Experimental CPU PyTorch LSTM SST forecasting service (v0.3 Phase 2).

Reads cached NOAA Virtual Station ``climate_rows``, enforces strict daily calendar
continuity (``freq='D'``) over a 60-day lookback window without interpolation or
extrapolation, and serves experimental 7/14/30-day SST trajectory forecasts.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np
import pandas as pd
from safetensors.torch import load_file as safetensors_load_file
from sqlalchemy import desc, select
from sqlalchemy.orm import Session
import torch
from torch import nn

from app.config import Settings
from app.exceptions import AppError
from app.models import ClimateRowRecord, ClimateSnapshot, Region
from app.schemas.forecast import (
    SstBaselineMetrics,
    SstForecastResponse,
    SstHorizonBenchmark,
    SstHorizonPrediction,
)
from app.services.climate import get_latest_snapshot, get_region_or_404

EXPERIMENTAL_DISCLAIMER = (
    "Experimental regional SST trajectory forecast from a CPU PyTorch LSTM trained on "
    "NOAA CRW Virtual Station history. This is NOT a validated coral bleaching prediction "
    "and does not replace official NOAA CRW 4-Month Outlook."
)


class SstLstmNet(nn.Module):
    """Architecture matching ``experiments/v03/lstm_sst.py`` for safetensors reload."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        num_horizons: int = 3,
        predict_delta: bool = True,
    ) -> None:
        super().__init__()
        self.predict_delta = predict_delta
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=effective_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_horizons),
        )

    def forward(self, x: torch.Tensor, last_sst: torch.Tensor | None = None) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        raw_out = self.head(last_hidden)
        if self.predict_delta:
            if last_sst is None:
                raise ValueError("last_sst is required when predict_delta=True")
            return last_sst.unsqueeze(-1) + raw_out
        return raw_out


class SstForecastService:
    """Thread-safe lazy loader & inference wrapper for the experimental LSTM SST model."""

    def __init__(self, model_dir: Path, artifact_dir: Path) -> None:
        self.model_dir = model_dir
        self.artifact_dir = artifact_dir
        self._lock = threading.Lock()
        self._model: SstLstmNet | None = None
        self._config: dict[str, Any] | None = None
        self._scaler: dict[str, Any] | None = None
        self._benchmarks_cache: dict[str, Any] | None = None

    def is_available(self) -> bool:
        return (
            (self.model_dir / "config.json").is_file()
            and (self.model_dir / "scaler.json").is_file()
            and (self.model_dir / "model.safetensors").is_file()
        )

    def _ensure_loaded(self) -> tuple[SstLstmNet, dict[str, Any], dict[str, Any]]:
        if self._model is not None and self._config is not None and self._scaler is not None:
            return self._model, self._config, self._scaler

        with self._lock:
            if self._model is not None and self._config is not None and self._scaler is not None:
                return self._model, self._config, self._scaler

            cfg_path = self.model_dir / "config.json"
            scaler_path = self.model_dir / "scaler.json"
            weights_path = self.model_dir / "model.safetensors"
            if not (cfg_path.is_file() and scaler_path.is_file() and weights_path.is_file()):
                raise AppError(
                    status_code=503,
                    code="SST_FORECAST_UNAVAILABLE",
                    message="LSTM SST forecast model weights or configuration files are not present.",
                )

            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            scaler = json.loads(scaler_path.read_text(encoding="utf-8"))

            model = SstLstmNet(
                input_dim=int(config["input_dim"]),
                hidden_size=int(config["hidden_size"]),
                num_layers=int(config["num_layers"]),
                dropout=float(config.get("dropout", 0.15)),
                num_horizons=len(config["horizons"]),
                predict_delta=bool(config.get("predict_delta", True)),
            )
            state = safetensors_load_file(str(weights_path), device="cpu")
            model.load_state_dict(state)
            model.eval()

            self._config = config
            self._scaler = scaler
            self._model = model
            return model, config, scaler

    def _load_region_benchmarks(self, region_id: str) -> list[SstHorizonBenchmark]:
        eval_path = self.artifact_dir / "evaluation_summary.json"
        if self._benchmarks_cache is None and eval_path.is_file():
            with self._lock:
                if self._benchmarks_cache is None and eval_path.is_file():
                    try:
                        self._benchmarks_cache = json.loads(eval_path.read_text(encoding="utf-8"))
                    except Exception:
                        self._benchmarks_cache = {}
        benchmarks_cache = self._benchmarks_cache
        if not benchmarks_cache:
            return []

        station_entry = (
            benchmarks_cache.get("held_out_test_metrics", {}).get(region_id, {})
        )
        horizons_map = station_entry.get("horizons", {})
        out: list[SstHorizonBenchmark] = []
        for _, item in sorted(horizons_map.items(), key=lambda kv: int(kv[1]["horizon_days"])):
            out.append(
                SstHorizonBenchmark(
                    horizon_days=int(item["horizon_days"]),
                    n_test_windows=int(item["n_test_windows"]),
                    lstm=SstBaselineMetrics(**item["lstm"]),
                    persistence=SstBaselineMetrics(**item["persistence"]),
                    train_doy_climatology=SstBaselineMetrics(**item["train_doy_climatology"]),
                    lstm_beats_persistence=bool(item["lstm_beats_persistence"]),
                    lstm_beats_climatology=bool(item["lstm_beats_climatology"]),
                )
            )
        return out


def _count_consecutive_valid_tail(
    rows: list[ClimateRowRecord],
    *,
    required_cols: list[str],
    lookback_days: int,
) -> tuple[int, pd.DataFrame | None, dt.date | None]:
    """Reindex rows strictly on daily calendar (freq='D') and count valid tail length."""
    if not rows:
        return 0, None, None

    records = [
        {
            "date": r.date,
            "sst_c": float(r.sst_c) if r.sst_c is not None else np.nan,
            "anomaly_c": float(r.anomaly_c) if r.anomaly_c is not None else np.nan,
            "sst_min_c": float(r.sst_min_c) if r.sst_min_c is not None else np.nan,
            "sst_max_c": float(r.sst_max_c) if r.sst_max_c is not None else np.nan,
        }
        for r in rows
    ]
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    latest_ts = df.index.max()
    start_ts = latest_ts - pd.Timedelta(days=lookback_days - 1)
    cal_idx = pd.date_range(start=start_ts, end=latest_ts, freq="D")
    df_tail = df.reindex(cal_idx)

    valid_mask = df_tail[required_cols].notna().all(axis=1).to_numpy()
    consecutive = 0
    for is_ok in reversed(valid_mask):
        if bool(is_ok):
            consecutive += 1
        else:
            break

    return consecutive, df_tail, latest_ts.date()


def generate_region_forecast(
    db: Session,
    *,
    region_id: str,
    as_of: dt.date | None,
    settings: Settings,
    service: SstForecastService,
) -> SstForecastResponse:
    if not settings.enable_sst_forecast:
        raise AppError(
            status_code=503,
            code="SST_FORECAST_DISABLED",
            message="Experimental PyTorch LSTM SST forecasting is disabled in configuration.",
        )

    today_utc = dt.datetime.now(dt.timezone.utc).date()
    if as_of is not None and as_of > today_utc:
        raise AppError(
            status_code=422,
            code="FUTURE_DATE_NOT_ALLOWED",
            message="Requested as_of date cannot be in the future.",
            field="as_of",
        )

    region: Region = get_region_or_404(db, region_id)
    model, config, scaler = service._ensure_loaded()
    model_id = str(config.get("model_id", "reefguard-lstm-sst-v03"))
    license_name = str(config.get("license", "agpl-3.0"))
    lookback = int(config.get("lookback_days", 60))
    horizons = [int(h) for h in config.get("horizons", [7, 14, 30])]
    station_order = list(config.get("station_order", []))
    scaled_features = list(scaler["scaled_features"])
    benchmarks = service._load_region_benchmarks(region.id)

    warnings_list = [
        f"Regional 5 km satellite virtual station indicator ({region.name}); not a direct colony temperature sensor.",
        "Experimental LSTM SST trajectory output only; never use as a validated coral bleaching prediction.",
    ]

    if region.id not in station_order:
        warnings_list.append(
            f"Station '{region.id}' is outside the trained LSTM station roster ({', '.join(station_order)})."
        )
        return SstForecastResponse(
            region_id=region.id,
            station_name=region.name,
            status="unavailable",
            model_id=model_id,
            license=license_name,
            lookback_days_required=lookback,
            valid_consecutive_days=0,
            forecasts=[],
            benchmarks=benchmarks,
            disclaimer=EXPERIMENTAL_DISCLAIMER,
            warnings=warnings_list,
        )

    snapshot: ClimateSnapshot | None = get_latest_snapshot(db, region.id)
    if snapshot is None:
        warnings_list.append("No cached NOAA snapshot available for this region.")
        return SstForecastResponse(
            region_id=region.id,
            station_name=region.name,
            status="unavailable",
            model_id=model_id,
            license=license_name,
            lookback_days_required=lookback,
            valid_consecutive_days=0,
            forecasts=[],
            benchmarks=benchmarks,
            disclaimer=EXPERIMENTAL_DISCLAIMER,
            warnings=warnings_list,
        )

    # Fetch at most lookback+30 recent calendar days ending at as_of (or latest)
    latest_stmt = select(ClimateRowRecord.date).where(
        ClimateRowRecord.snapshot_id == snapshot.id
    )
    if as_of is not None:
        latest_stmt = latest_stmt.where(ClimateRowRecord.date <= as_of)
    latest_date = db.scalar(latest_stmt.order_by(desc(ClimateRowRecord.date)).limit(1))

    if latest_date is None:
        warnings_list.append("No cached NOAA climate rows available for the requested date window.")
        return SstForecastResponse(
            region_id=region.id,
            station_name=region.name,
            status="insufficient_history",
            model_id=model_id,
            license=license_name,
            lookback_days_required=lookback,
            valid_consecutive_days=0,
            forecasts=[],
            benchmarks=benchmarks,
            disclaimer=EXPERIMENTAL_DISCLAIMER,
            warnings=warnings_list,
        )

    cutoff = latest_date - dt.timedelta(days=lookback - 1)
    rows_db = list(
        db.scalars(
            select(ClimateRowRecord)
            .where(
                ClimateRowRecord.snapshot_id == snapshot.id,
                ClimateRowRecord.date >= cutoff,
                ClimateRowRecord.date <= latest_date,
            )
            .order_by(ClimateRowRecord.date.asc())
        ).all()
    )

    consecutive_valid, df_tail, obs_date = _count_consecutive_valid_tail(
        rows_db, required_cols=scaled_features, lookback_days=lookback
    )

    latest_sst: float | None = None
    if df_tail is not None and obs_date is not None:
        raw_last = df_tail["sst_c"].iloc[-1]
        if math.isfinite(float(raw_last)):
            latest_sst = round(float(raw_last), 4)

    if df_tail is None or obs_date is None or consecutive_valid < lookback or latest_sst is None:
        warnings_list.append(
            f"Insufficient continuous daily NOAA history: found {consecutive_valid} valid consecutive calendar days ending {obs_date.isoformat() if obs_date else 'N/A'}; require {lookback} continuous days with non-null {', '.join(scaled_features)} (no extrapolation applied)."
        )
        return SstForecastResponse(
            region_id=region.id,
            station_name=region.name,
            status="insufficient_history",
            model_id=model_id,
            license=license_name,
            lookback_days_required=lookback,
            valid_consecutive_days=consecutive_valid,
            observation_date=obs_date.isoformat() if obs_date else None,
            latest_sst_c=latest_sst,
            forecasts=[],
            benchmarks=benchmarks,
            disclaimer=EXPERIMENTAL_DISCLAIMER,
            warnings=warnings_list,
        )

    # Build normalized feature tensor for [latest - 59 .. latest]
    phys = df_tail[scaled_features].to_numpy(dtype=np.float32)
    mean = np.asarray(scaler["mean"], dtype=np.float32)[None, :]
    std = np.asarray(scaler["std"], dtype=np.float32)[None, :]
    phys_scaled = (phys - mean) / std

    doy = df_tail.index.day_of_year.to_numpy(dtype=np.float32)
    cyc = np.stack(
        [
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
        ],
        axis=1,
    ).astype(np.float32)

    onehot = np.zeros((lookback, len(station_order)), dtype=np.float32)
    onehot[:, station_order.index(region.id)] = 1.0

    x_seq = np.concatenate([phys_scaled, cyc, onehot], axis=1)[None, :, :]
    x_tensor = torch.from_numpy(x_seq)
    last_sst_tensor = torch.tensor([float(df_tail["sst_c"].iloc[-1])], dtype=torch.float32)

    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    with torch.inference_mode():
        pred_arr = model(x_tensor, last_sst_tensor).squeeze(0).cpu().numpy()

    forecasts = [
        SstHorizonPrediction(
            horizon_days=h,
            target_date=(obs_date + dt.timedelta(days=h)).isoformat(),
            predicted_sst_c=round(float(pred_arr[i]), 3),
            delta_from_latest_c=round(float(pred_arr[i]) - float(df_tail["sst_c"].iloc[-1]), 3),
        )
        for i, h in enumerate(horizons)
    ]

    return SstForecastResponse(
        region_id=region.id,
        station_name=region.name,
        status="ready",
        model_id=model_id,
        license=license_name,
        lookback_days_required=lookback,
        valid_consecutive_days=consecutive_valid,
        observation_date=obs_date.isoformat(),
        latest_sst_c=latest_sst,
        forecasts=forecasts,
        benchmarks=benchmarks,
        disclaimer=EXPERIMENTAL_DISCLAIMER,
        warnings=warnings_list,
    )
