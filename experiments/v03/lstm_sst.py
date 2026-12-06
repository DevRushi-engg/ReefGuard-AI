"""Leak-free PyTorch LSTM Sea Surface Temperature (SST) forecasting experiment (Phase 2).

Enforces strict scientific and leakage controls:
1. Loads NOAA Virtual Station observations via ``app.services.climate.parse_noaa_station_text``.
2. Reindexes each station onto a continuous daily calendar (``freq='D'``) BEFORE windowing.
   Never shifts across missing-date gaps and never interpolates or backfills targets.
3. Excludes any window with missing values inside the 60-day lookback or at target horizons
   {7, 14, 30}.
4. Chronological Train / Val / Test split with >= 30-day purge gap (default 60 days) and
   strict full-window containment inside each partition so zero lookback or target dates overlap.
5. Fits ``StandardScaler`` and Day-of-Year (DOY) climatology strictly on Train split only.
6. Trains deterministic CPU PyTorch LSTM (``torch.set_num_threads(4)``) with validation early
   stopping and evaluates held-out MAE & RMSE per station x horizon against BOTH:
   - Last-value persistence: ``y_hat(t+h) = sst(t)``
   - Train-only DOY climatology: mean train ``sst_c`` for target DOY.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
from pathlib import Path
import random
import resource
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.climate import ALLOWLISTED_STATIONS, parse_noaa_station_text  # noqa: E402

STATION_IDS: tuple[str, ...] = ("lakshadweep", "gulf_of_kutch", "gulf_of_mannar")
SCALED_FEATURES: tuple[str, ...] = ("sst_c", "anomaly_c", "sst_min_c", "sst_max_c")
CYCLICAL_FEATURES: tuple[str, ...] = ("doy_sin", "doy_cos")
LOOKBACK_DAYS = 60
HORIZONS: tuple[int, ...] = (7, 14, 30)
PURGE_DAYS_DEFAULT = 60
SEED_DEFAULT = 42


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _get_peak_rss_mb() -> float:
    # Linux ru_maxrss is in KiB
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _find_latest_cached_txt(station_id: str, noaa_dir: Path) -> Path:
    station_dir = noaa_dir / station_id
    candidates = sorted(
        station_dir.glob("*.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No cached NOAA .txt file found in {station_dir}")
    return candidates[0]


def load_station_daily_df(station_id: str, noaa_dir: Path) -> tuple[pd.DataFrame, str]:
    txt_path = _find_latest_cached_txt(station_id, noaa_dir)
    raw_bytes = txt_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    parsed = parse_noaa_station_text(
        raw_bytes.decode("utf-8-sig"),
        today_utc=max(dt.datetime.now(dt.timezone.utc).date(), dt.date(2026, 12, 31)),
    )
    return rows_to_daily_calendar_df(parsed.rows), sha256


def rows_to_daily_calendar_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Reindex observation rows onto a strict continuous daily calendar (freq='D').

    Never interpolates or backfills missing days. Missing dates become NaN rows.
    """
    df = pd.DataFrame(rows).copy()
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].duplicated().any():
        raise ValueError("Duplicate dates encountered during calendar reindexing")
    df = df.set_index("date").sort_index()
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
    df_daily = df.reindex(full_idx)
    for col in SCALED_FEATURES:
        df_daily[col] = pd.to_numeric(df_daily[col], errors="coerce").astype(np.float64)
    doy = df_daily.index.day_of_year.to_numpy(dtype=np.float64)
    df_daily["doy"] = df_daily.index.day_of_year.astype(np.int32)
    df_daily["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df_daily["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    return df_daily


@dataclass(frozen=True)
class SplitBounds:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    purge_days: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_start": self.train_start.date().isoformat(),
            "train_end": self.train_end.date().isoformat(),
            "purge_1_days": int((self.val_start - self.train_end).days - 1),
            "val_start": self.val_start.date().isoformat(),
            "val_end": self.val_end.date().isoformat(),
            "purge_2_days": int((self.test_start - self.val_end).days - 1),
            "test_start": self.test_start.date().isoformat(),
            "test_end": self.test_end.date().isoformat(),
            "configured_purge_days": self.purge_days,
        }


def compute_chronological_splits(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    purge_days: int = PURGE_DAYS_DEFAULT,
) -> SplitBounds:
    if purge_days < 30:
        raise ValueError(f"purge_days must be >= 30 to prevent target leakage (got {purge_days})")
    total_days = (end_date - start_date).days + 1
    usable_days = total_days - 2 * purge_days
    if usable_days < 365:
        raise ValueError(f"Insufficient span ({total_days} days) for split + purge gaps")

    train_days = int(round(usable_days * train_frac))
    val_days = int(round(usable_days * val_frac))

    train_start = start_date
    train_end = train_start + pd.Timedelta(days=train_days - 1)
    val_start = train_end + pd.Timedelta(days=purge_days + 1)
    val_end = val_start + pd.Timedelta(days=val_days - 1)
    test_start = val_end + pd.Timedelta(days=purge_days + 1)
    test_end = end_date

    if not (train_end < val_start and val_end < test_start and test_start < test_end):
        raise ValueError("Invalid chronological split ordering")
    return SplitBounds(
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
        test_end=test_end,
        purge_days=purge_days,
    )


@dataclass
class PartitionWindows:
    x_raw: np.ndarray  # (N, L, 4 + 2 + S) unscaled physical + cyclical + one-hot
    y_target: np.ndarray  # (N, len(HORIZONS)) target SST(t+h) in deg C
    last_sst: np.ndarray  # (N,) SST(t) in deg C
    anchor_dates: list[str]  # t isoformat
    target_dates: list[list[str]]  # [t+7, t+14, t+30] isoformat
    target_doys: np.ndarray  # (N, len(HORIZONS)) int32 DOY of target date
    station_ids: list[str]


def build_partition_windows(
    df_daily: pd.DataFrame,
    *,
    station_id: str,
    station_order: tuple[str, ...],
    part_start: pd.Timestamp,
    part_end: pd.Timestamp,
    lookback: int = LOOKBACK_DAYS,
    horizons: tuple[int, ...] = HORIZONS,
) -> PartitionWindows:
    """Build strictly leak-free sliding windows contained wholly within [part_start, part_end].

    Excludes any window where any lookback step [t - lookback + 1 .. t] has NaN in
    SCALED_FEATURES + CYCLICAL_FEATURES OR any target horizon t + h has NaN in sst_c.
    """
    sub = df_daily.loc[part_start:part_end]
    dates = sub.index
    n = len(sub)
    max_h = max(horizons)

    phys = sub[list(SCALED_FEATURES)].to_numpy(dtype=np.float64)
    cyc = sub[list(CYCLICAL_FEATURES)].to_numpy(dtype=np.float64)
    sst = sub["sst_c"].to_numpy(dtype=np.float64)
    doys = sub["doy"].to_numpy(dtype=np.int32)

    onehot = np.zeros((len(station_order),), dtype=np.float64)
    onehot[station_order.index(station_id)] = 1.0

    feat_valid = (~np.isnan(phys).any(axis=1)) & (~np.isnan(cyc).any(axis=1))
    sst_valid = ~np.isnan(sst)

    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    last_sst_list: list[float] = []
    anchor_dates: list[str] = []
    target_dates: list[list[str]] = []
    target_doys: list[list[int]] = []

    for t in range(lookback - 1, n - max_h):
        if not feat_valid[t - lookback + 1 : t + 1].all():
            continue
        if not all(sst_valid[t + h] for h in horizons):
            continue

        onehot_seq = np.repeat(onehot[None, :], lookback, axis=0)
        win = np.concatenate(
            [phys[t - lookback + 1 : t + 1], cyc[t - lookback + 1 : t + 1], onehot_seq],
            axis=1,
        )
        x_list.append(win)
        y_list.append(np.array([sst[t + h] for h in horizons], dtype=np.float64))
        last_sst_list.append(float(sst[t]))
        anchor_dates.append(dates[t].date().isoformat())
        target_dates.append([dates[t + h].date().isoformat() for h in horizons])
        target_doys.append([int(doys[t + h]) for h in horizons])

    num_features = len(SCALED_FEATURES) + len(CYCLICAL_FEATURES) + len(station_order)
    if not x_list:
        return PartitionWindows(
            x_raw=np.zeros((0, lookback, num_features), dtype=np.float64),
            y_target=np.zeros((0, len(horizons)), dtype=np.float64),
            last_sst=np.zeros((0,), dtype=np.float64),
            anchor_dates=[],
            target_dates=[],
            target_doys=np.zeros((0, len(horizons)), dtype=np.int32),
            station_ids=[],
        )

    return PartitionWindows(
        x_raw=np.stack(x_list, axis=0),
        y_target=np.stack(y_list, axis=0),
        last_sst=np.asarray(last_sst_list, dtype=np.float64),
        anchor_dates=anchor_dates,
        target_dates=target_dates,
        target_doys=np.asarray(target_doys, dtype=np.int32),
        station_ids=[station_id] * len(x_list),
    )


def fit_train_scaler(x_train_raw: np.ndarray) -> dict[str, Any]:
    """Fit mean/std strictly on Train split physical features (first len(SCALED_FEATURES) cols)."""
    n_scaled = len(SCALED_FEATURES)
    if x_train_raw.shape[0] == 0:
        raise ValueError("Cannot fit scaler on empty training windows")
    phys = x_train_raw[:, :, :n_scaled].reshape(-1, n_scaled)
    mean = np.mean(phys, axis=0)
    std = np.std(phys, axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return {
        "scaled_features": list(SCALED_FEATURES),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
    }


def apply_scaler(x_raw: np.ndarray, scaler: dict[str, Any]) -> np.ndarray:
    x = x_raw.astype(np.float32, copy=True)
    n_scaled = len(scaler["scaled_features"])
    mean = np.asarray(scaler["mean"], dtype=np.float32)[None, None, :]
    std = np.asarray(scaler["std"], dtype=np.float32)[None, None, :]
    x[:, :, :n_scaled] = (x[:, :, :n_scaled] - mean) / std
    return x


def compute_train_doy_climatology(
    station_dfs: dict[str, pd.DataFrame],
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
) -> dict[str, dict[int, float]]:
    """Compute per-station mean SST by calendar day-of-year strictly from Train partition."""
    clim: dict[str, dict[int, float]] = {}
    for sid, df_daily in station_dfs.items():
        train_sub = df_daily.loc[train_start:train_end]
        valid = train_sub.dropna(subset=["sst_c"])
        global_mean = float(valid["sst_c"].mean())
        grouped = valid.groupby("doy")["sst_c"].mean().to_dict()
        clim[sid] = {
            doy: float(grouped.get(doy, global_mean))
            for doy in range(1, 367)
        }
    return clim


class SstLstmNet(nn.Module):
    """Lightweight CPU PyTorch LSTM predicting multi-horizon SST deltas over latest SST."""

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


def _concat_windows(parts: list[PartitionWindows]) -> PartitionWindows:
    return PartitionWindows(
        x_raw=np.concatenate([p.x_raw for p in parts], axis=0),
        y_target=np.concatenate([p.y_target for p in parts], axis=0),
        last_sst=np.concatenate([p.last_sst for p in parts], axis=0),
        anchor_dates=[d for p in parts for d in p.anchor_dates],
        target_dates=[d for p in parts for d in p.target_dates],
        target_doys=np.concatenate([p.target_doys for p in parts], axis=0),
        station_ids=[s for p in parts for s in p.station_ids],
    )


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {"mae_c": round(mae, 4), "rmse_c": round(rmse, 4)}


def train_lstm_model(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    last_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    last_val: np.ndarray,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.15,
    predict_delta: bool = True,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    max_epochs: int = 40,
    patience: int = 8,
    seed: int = SEED_DEFAULT,
) -> tuple[SstLstmNet, dict[str, list[float]], int, float]:
    set_deterministic_seed(seed)
    model = SstLstmNet(
        input_dim=x_train.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_horizons=y_train.shape[-1],
        predict_delta=predict_delta,
    )

    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(last_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    x_val_t = torch.from_numpy(x_val)
    last_val_t = torch.from_numpy(last_val.astype(np.float32))
    y_val_t = torch.from_numpy(y_val.astype(np.float32))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0
        for bx, blast, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            preds = model(bx, blast)
            loss = criterion(preds, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * bx.size(0)
            total_items += bx.size(0)

        train_mse = total_loss / max(total_items, 1)

        model.eval()
        with torch.inference_mode():
            val_preds = model(x_val_t, last_val_t)
            val_mse = float(criterion(val_preds, y_val_t).item())

        history["train_loss"].append(round(train_mse, 6))
        history["val_loss"].append(round(val_mse, 6))

        if val_mse < best_val_loss - 1e-6:
            best_val_loss = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_epoch, best_val_loss


def _save_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    epochs = list(range(1, len(history["train_loss"]) + 1))
    ax.plot(epochs, history["train_loss"], label="Train MSE", color="#102D43", linewidth=1.8)
    ax.plot(epochs, history["val_loss"], label="Validation MSE", color="#087F83", linewidth=1.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (°C²)")
    ax.set_title("PyTorch LSTM SST Training vs Validation Loss (Chronological Split)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_actual_vs_predicted_plot(
    test_windows_by_station: dict[str, PartitionWindows],
    preds_by_station: dict[str, np.ndarray],
    clim_preds_by_station: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), dpi=150, sharex=False)
    horizon_idx = 2  # 30-day horizon shows clearest trajectory separation
    for ax, sid in zip(axes, STATION_IDS):
        pw = test_windows_by_station[sid]
        dates = pd.to_datetime([td[horizon_idx] for td in pw.target_dates])
        actual = pw.y_target[:, horizon_idx]
        lstm_p = preds_by_station[sid][:, horizon_idx]
        pers_p = pw.last_sst
        clim_p = clim_preds_by_station[sid][:, horizon_idx]

        # Plot last ~730 days (2 years) of held-out test set for legible visual comparison
        sl = slice(-min(730, len(dates)), None)
        ax.plot(dates[sl], actual[sl], label="Actual NOAA SST", color="#102D43", linewidth=1.6)
        ax.plot(dates[sl], lstm_p[sl], label="LSTM (30d)", color="#087F83", linewidth=1.4)
        ax.plot(
            dates[sl],
            pers_p[sl],
            label="Persistence (30d)",
            color="#AD3737",
            linestyle="--",
            linewidth=1.0,
            alpha=0.75,
        )
        ax.plot(
            dates[sl],
            clim_p[sl],
            label="Train DOY Clim (30d)",
            color="#64748B",
            linestyle=":",
            linewidth=1.2,
            alpha=0.85,
        )
        ax.set_title(f"{ALLOWLISTED_STATIONS[sid]['name']} — Held-Out Test 30-Day Horizon (Recent 2 Years)")
        ax.set_ylabel("SST (°C)")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", ncol=4, fontsize=8)

    axes[-1].set_xlabel("Target Date")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_experiment(
    *,
    noaa_dir: Path,
    model_dir: Path,
    artifact_dir: Path,
    feasibility_only: bool = False,
    seed: int = SEED_DEFAULT,
    hidden_size: int = 64,
    num_layers: int = 2,
    max_epochs: int = 40,
) -> dict[str, Any]:
    torch.set_num_threads(4)
    set_deterministic_seed(seed)
    t0 = time.perf_counter()

    station_dfs: dict[str, pd.DataFrame] = {}
    station_hashes: dict[str, str] = {}
    for sid in STATION_IDS:
        df_daily, sha = load_station_daily_df(sid, noaa_dir)
        station_dfs[sid] = df_daily
        station_hashes[sid] = sha

    # Use overlapping global date bounds so splits align cleanly across stations
    global_start = max(df.index.min() for df in station_dfs.values())
    global_end = min(df.index.max() for df in station_dfs.values())
    splits = compute_chronological_splits(
        global_start, global_end, train_frac=0.70, val_frac=0.15, purge_days=PURGE_DAYS_DEFAULT
    )

    if feasibility_only:
        sid = "lakshadweep"
        tr_w = build_partition_windows(
            station_dfs[sid],
            station_id=sid,
            station_order=STATION_IDS,
            part_start=splits.train_start,
            part_end=splits.train_end,
        )
        va_w = build_partition_windows(
            station_dfs[sid],
            station_id=sid,
            station_order=STATION_IDS,
            part_start=splits.val_start,
            part_end=splits.val_end,
        )
        scaler = fit_train_scaler(tr_w.x_raw)
        x_tr = apply_scaler(tr_w.x_raw, scaler)
        x_va = apply_scaler(va_w.x_raw, scaler)
        ft0 = time.perf_counter()
        _, hist, best_ep, best_val = train_lstm_model(
            x_train=x_tr,
            y_train=tr_w.y_target,
            last_train=tr_w.last_sst,
            x_val=x_va,
            y_val=va_w.y_target,
            last_val=va_w.last_sst,
            hidden_size=hidden_size,
            num_layers=num_layers,
            max_epochs=3,
            patience=3,
            seed=seed,
        )
        elapsed = round(time.perf_counter() - ft0, 3)
        res = {
            "mode": "feasibility_only",
            "station": sid,
            "train_windows": int(x_tr.shape[0]),
            "val_windows": int(x_va.shape[0]),
            "epochs_run": len(hist["train_loss"]),
            "elapsed_sec": elapsed,
            "peak_rss_mb": _get_peak_rss_mb(),
            "best_val_mse": round(best_val, 6),
        }
        print("FEASIBILITY_CHECK:", json.dumps(res, indent=2))
        return res

    # Build strictly non-overlapping partitions for all 3 stations
    train_parts: list[PartitionWindows] = []
    val_parts: list[PartitionWindows] = []
    test_parts_by_station: dict[str, PartitionWindows] = {}
    val_parts_by_station: dict[str, PartitionWindows] = {}

    for sid in STATION_IDS:
        df_daily = station_dfs[sid]
        train_parts.append(
            build_partition_windows(
                df_daily,
                station_id=sid,
                station_order=STATION_IDS,
                part_start=splits.train_start,
                part_end=splits.train_end,
            )
        )
        vp = build_partition_windows(
            df_daily,
            station_id=sid,
            station_order=STATION_IDS,
            part_start=splits.val_start,
            part_end=splits.val_end,
        )
        val_parts.append(vp)
        val_parts_by_station[sid] = vp

        tp = build_partition_windows(
            df_daily,
            station_id=sid,
            station_order=STATION_IDS,
            part_start=splits.test_start,
            part_end=splits.test_end,
        )
        test_parts_by_station[sid] = tp

    train_all = _concat_windows(train_parts)
    val_all = _concat_windows(val_parts)

    # Fit scaler & DOY climatology strictly on Train split
    scaler = fit_train_scaler(train_all.x_raw)
    train_doy_clim = compute_train_doy_climatology(
        station_dfs, splits.train_start, splits.train_end
    )

    x_train_scaled = apply_scaler(train_all.x_raw, scaler)
    x_val_scaled = apply_scaler(val_all.x_raw, scaler)

    # Select predict_delta vs direct strictly on Validation set (never on Test!)
    val_candidates: dict[str, dict[str, Any]] = {}
    best_candidate_name = "delta"
    best_candidate_val_mse = float("inf")
    best_model: SstLstmNet | None = None
    best_history: dict[str, list[float]] | None = None
    best_epoch = 0

    for mode_name, use_delta in (("delta", True), ("direct", False)):
        m, hist, ep, val_mse = train_lstm_model(
            x_train=x_train_scaled,
            y_train=train_all.y_target,
            last_train=train_all.last_sst,
            x_val=x_val_scaled,
            y_val=val_all.y_target,
            last_val=val_all.last_sst,
            hidden_size=hidden_size,
            num_layers=num_layers,
            predict_delta=use_delta,
            max_epochs=max_epochs,
            patience=8,
            seed=seed,
        )
        val_candidates[mode_name] = {
            "best_epoch": ep,
            "best_val_mse": round(val_mse, 6),
            "epochs_trained": len(hist["train_loss"]),
        }
        if val_mse < best_candidate_val_mse:
            best_candidate_val_mse = val_mse
            best_candidate_name = mode_name
            best_model = m
            best_history = hist
            best_epoch = ep

    assert best_model is not None and best_history is not None
    predict_delta = best_candidate_name == "delta"

    # Save weights using safetensors and verify round-trip load
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    weights_path = model_dir / "model.safetensors"
    safetensors_save_file(best_model.state_dict(), str(weights_path))

    # Reload from safetensors to verify exact deserialization
    reloaded = SstLstmNet(
        input_dim=x_train_scaled.shape[-1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=0.15,
        num_horizons=len(HORIZONS),
        predict_delta=predict_delta,
    )
    reloaded.load_state_dict(safetensors_load_file(str(weights_path), device="cpu"))
    reloaded.eval()

    # Held-out Test evaluation per station x horizon
    per_station_metrics: dict[str, Any] = {}
    preds_by_station: dict[str, np.ndarray] = {}
    clim_preds_by_station: dict[str, np.ndarray] = {}
    beats_both_all = 0
    total_cells = 0

    for sid in STATION_IDS:
        tp = test_parts_by_station[sid]
        x_test_scaled = apply_scaler(tp.x_raw, scaler)
        with torch.inference_mode():
            lstm_pred = (
                reloaded(
                    torch.from_numpy(x_test_scaled),
                    torch.from_numpy(tp.last_sst.astype(np.float32)),
                )
                .cpu()
                .numpy()
            )
        preds_by_station[sid] = lstm_pred

        pers_pred = np.repeat(tp.last_sst[:, None], len(HORIZONS), axis=1)
        clim_pred = np.array(
            [
                [train_doy_clim[sid][int(doy)] for doy in row_doys]
                for row_doys in tp.target_doys
            ],
            dtype=np.float64,
        )
        clim_preds_by_station[sid] = clim_pred

        horizons_report: dict[str, Any] = {}
        for h_idx, h in enumerate(HORIZONS):
            y_true_h = tp.y_target[:, h_idx]
            m_lstm = _compute_metrics(y_true_h, lstm_pred[:, h_idx])
            m_pers = _compute_metrics(y_true_h, pers_pred[:, h_idx])
            m_clim = _compute_metrics(y_true_h, clim_pred[:, h_idx])
            beats_pers = (
                m_lstm["mae_c"] < m_pers["mae_c"] and m_lstm["rmse_c"] < m_pers["rmse_c"]
            )
            beats_clim = (
                m_lstm["mae_c"] < m_clim["mae_c"] and m_lstm["rmse_c"] < m_clim["rmse_c"]
            )
            total_cells += 1
            if beats_pers and beats_clim:
                beats_both_all += 1

            horizons_report[f"{h}d"] = {
                "horizon_days": h,
                "n_test_windows": int(len(y_true_h)),
                "lstm": m_lstm,
                "persistence": m_pers,
                "train_doy_climatology": m_clim,
                "lstm_beats_persistence": beats_pers,
                "lstm_beats_climatology": beats_clim,
                "lstm_beats_both_baselines": beats_pers and beats_clim,
            }

        per_station_metrics[sid] = {
            "station_name": ALLOWLISTED_STATIONS[sid]["name"],
            "test_windows": int(tp.x_raw.shape[0]),
            "test_anchor_range": [tp.anchor_dates[0], tp.anchor_dates[-1]],
            "horizons": horizons_report,
        }

    # Gate decision: require LSTM to beat BOTH baselines in at least 7/9 station-horizons
    # AND have lower mean MAE across all 9 cells than both baselines
    all_lstm_mae = np.mean(
        [
            per_station_metrics[sid]["horizons"][f"{h}d"]["lstm"]["mae_c"]
            for sid in STATION_IDS
            for h in HORIZONS
        ]
    )
    all_pers_mae = np.mean(
        [
            per_station_metrics[sid]["horizons"][f"{h}d"]["persistence"]["mae_c"]
            for sid in STATION_IDS
            for h in HORIZONS
        ]
    )
    all_clim_mae = np.mean(
        [
            per_station_metrics[sid]["horizons"][f"{h}d"]["train_doy_climatology"]["mae_c"]
            for sid in STATION_IDS
            for h in HORIZONS
        ]
    )

    gate_passed = (
        beats_both_all >= 7
        and float(all_lstm_mae) < float(all_pers_mae)
        and float(all_lstm_mae) < float(all_clim_mae)
    )

    # Save scaler, config, plots, and evaluation summary
    config_payload = {
        "model_id": "reefguard-lstm-sst-v03",
        "license": "agpl-3.0",
        "lookback_days": LOOKBACK_DAYS,
        "horizons": list(HORIZONS),
        "station_order": list(STATION_IDS),
        "scaled_features": list(SCALED_FEATURES),
        "cyclical_features": list(CYCLICAL_FEATURES),
        "input_dim": int(x_train_scaled.shape[-1]),
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": 0.15,
        "predict_delta": predict_delta,
        "seed": seed,
        "splits": splits.to_dict(),
        "station_raw_sha256": station_hashes,
        "weights_file": "model.safetensors",
        "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
    }
    (model_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    (model_dir / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")

    curves_path = artifact_dir / "training_curves.png"
    avp_path = artifact_dir / "actual_vs_predicted.png"
    _save_training_curves(best_history, curves_path)
    _save_actual_vs_predicted_plot(
        test_parts_by_station, preds_by_station, clim_preds_by_station, avp_path
    )

    elapsed_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "num_threads": 4,
        "seed": seed,
        "elapsed_sec": elapsed_sec,
        "peak_rss_mb": _get_peak_rss_mb(),
        "splits": splits.to_dict(),
        "window_counts": {
            "train_total": int(train_all.x_raw.shape[0]),
            "val_total": int(val_all.x_raw.shape[0]),
            "test_by_station": {
                sid: int(test_parts_by_station[sid].x_raw.shape[0]) for sid in STATION_IDS
            },
        },
        "validation_mode_selection": {
            "selected_mode": best_candidate_name,
            "best_epoch": best_epoch,
            "candidates": val_candidates,
        },
        "training_history": best_history,
        "held_out_test_metrics": per_station_metrics,
        "aggregate_test_summary": {
            "mean_lstm_mae_c": round(float(all_lstm_mae), 4),
            "mean_persistence_mae_c": round(float(all_pers_mae), 4),
            "mean_climatology_mae_c": round(float(all_clim_mae), 4),
            "station_horizons_beating_both_baselines": beats_both_all,
            "total_station_horizons": total_cells,
        },
        "gate_decision": {
            "passed": gate_passed,
            "recommended_enable_sst_forecast": gate_passed,
            "disposition": (
                "Integrated — Custom Trained & Validated"
                if gate_passed
                else "Experimental / Research-Only (Gated — Not Live Integrated)"
            ),
            "note": (
                "Experimental regional SST trajectory forecasting only; never validated coral bleaching prediction."
            ),
        },
        "artifacts": {
            "weights": str(weights_path.relative_to(REPO_ROOT)),
            "config": str((model_dir / "config.json").relative_to(REPO_ROOT)),
            "scaler": str((model_dir / "scaler.json").relative_to(REPO_ROOT)),
            "training_curves": str(curves_path.relative_to(REPO_ROOT)),
            "actual_vs_predicted": str(avp_path.relative_to(REPO_ROOT)),
        },
    }
    eval_path = artifact_dir / "evaluation_summary.json"
    eval_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved evaluation summary to {eval_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate leak-free PyTorch LSTM SST model.")
    parser.add_argument("--noaa-dir", type=Path, default=REPO_ROOT / "artifacts" / "noaa")
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models" / "v03" / "lstm")
    parser.add_argument("--artifact-dir", type=Path, default=REPO_ROOT / "artifacts" / "v03" / "lstm")
    parser.add_argument("--feasibility-only", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=40)
    args = parser.parse_args()

    summary = run_experiment(
        noaa_dir=args.noaa_dir,
        model_dir=args.model_dir,
        artifact_dir=args.artifact_dir,
        feasibility_only=args.feasibility_only,
        seed=args.seed,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        max_epochs=args.max_epochs,
    )
    if not args.feasibility_only:
        print(json.dumps(summary["aggregate_test_summary"], indent=2))
        print(json.dumps(summary["gate_decision"], indent=2))


if __name__ == "__main__":
    main()
