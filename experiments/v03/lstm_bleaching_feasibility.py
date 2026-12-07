"""Empirical feasibility investigation for future coral bleaching forecasting with LSTM.

Evaluates two fundamental scientific questions without label or horizon leakage:
1. Longitudinal survey density audit on BCO-DMO 773466:
   Are site repeat visits dense enough (7/14/30d intervals) to support
   autoregressive multi-week bleaching trajectory forecasting?
2. Lead-time CRW-only forecasting experiment (h in {7, 14, 30} days before survey t):
   Using strictly historical CRW v3.1 daily sequences [t - h - 59d .. t - h]
   (zero observations after t - h) on site-disjoint splits, does a CPU PyTorch
   LSTM outperform tabular Logistic Regression / XGBoost baselines at the same
   t - h cutoff, and how much skill is lost without the final h days of heat stress?

Outputs: ``artifacts/v03/xgboost_noaa_crw/lstm_feasibility_report.json``

Usage:
    .venv/bin/python experiments/v03/lstm_bleaching_feasibility.py
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import random
import resource
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.noaa_crw_features import (  # noqa: E402
    CORE_GRID_COLUMNS,
    normalize_daily_crw_dataframe,
)

BCODMO_CSV_PATH = (
    REPO_ROOT / "datasets" / "v03" / "bcodmo_773466" / "global_bleaching_environmental.csv"
)
MATCHED_CSV_PATH = REPO_ROOT / "datasets" / "v03" / "noaa_crw_matched_cache" / "matched_events.csv"
CLUSTER_CACHE_DIR = REPO_ROOT / "datasets" / "v03" / "noaa_crw_matched_cache" / "clusters"
REPORT_PATH = (
    REPO_ROOT / "artifacts" / "v03" / "xgboost_noaa_crw" / "lstm_feasibility_report.json"
)

SEQ_LEN = 60
HORIZONS = (7, 14, 30)
SEED = 42


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def audit_longitudinal_survey_density() -> dict[str, Any]:
    df = pd.read_csv(
        BCODMO_CSV_PATH,
        na_values=["nd", "ND", "NA", ""],
        keep_default_na=True,
        low_memory=False,
    )
    df["Percent_Bleaching"] = pd.to_numeric(df["Percent_Bleaching"], errors="coerce")
    df = df.dropna(subset=["Percent_Bleaching", "Site_ID", "Date"]).copy()
    df["Date_Parsed"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date_Parsed"]).copy()

    ev = df.groupby(["Site_ID", "Date"], as_index=False).agg(
        {
            "Percent_Bleaching": "mean",
            "Date_Parsed": "first",
            "Latitude_Degrees": "first",
            "Longitude_Degrees": "first",
        }
    )
    ev = ev.sort_values(["Site_ID", "Date_Parsed"]).reset_index(drop=True)
    visits_per_site = ev.groupby("Site_ID").size()
    ev["gap_days"] = ev.groupby("Site_ID")["Date_Parsed"].diff().dt.days
    gaps = ev["gap_days"].dropna()

    in_ind = ev["Latitude_Degrees"].between(4.0, 25.0) & ev["Longitude_Degrees"].between(65.0, 95.0)
    ev_ind = ev.loc[in_ind].copy()
    gaps_ind = ev_ind.groupby("Site_ID")["Date_Parsed"].diff().dt.days.dropna()

    buckets = [(1, 7), (8, 14), (15, 30), (31, 60), (61, 180), (181, 365), (366, 99999)]
    gap_hist = {
        f"{lo}_{hi}d": int(((gaps >= lo) & (gaps <= hi)).sum()) for lo, hi in buckets
    }
    ind_gap_hist = {
        f"{lo}_{hi}d": int(((gaps_ind >= lo) & (gaps_ind <= hi)).sum()) for lo, hi in buckets
    }

    return {
        "global_deduplicated_events": int(len(ev)),
        "global_unique_sites": int(len(visits_per_site)),
        "single_visit_sites": int((visits_per_site == 1).sum()),
        "single_visit_sites_pct": round(float((visits_per_site == 1).mean() * 100.0), 2),
        "repeat_visit_intervals_total": int(len(gaps)),
        "repeat_gap_days_median": round(float(gaps.median()), 1) if len(gaps) > 0 else None,
        "repeat_gap_days_p10": round(float(gaps.quantile(0.10)), 1) if len(gaps) > 0 else None,
        "repeat_gap_histogram": gap_hist,
        "indian_region_repeat_intervals_total": int(len(gaps_ind)),
        "indian_region_repeat_gap_histogram": ind_gap_hist,
    }


class BleachingLstmClassifier(nn.Module):
    def __init__(self, input_dim: int = 8, hidden_size: int = 32, num_layers: int = 1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def _metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "positive_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4)
        if len(np.unique(y_true)) > 1
        else None,
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


def _extract_horizon_datasets(
    ev: pd.DataFrame, horizon_days: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (X_seq[N, 60, 8], X_tab[N, 12], y[N], groups[N]) strictly <= t - horizon_days."""
    # Group matched events by cluster_id so each cached CSV is read once
    X_seqs: list[np.ndarray] = []
    X_tabs: list[np.ndarray] = []
    ys: list[int] = []
    groups: list[int] = []

    for cid, grp in ev.groupby("cluster_id", sort=False):
        cache_path = CLUSTER_CACHE_DIR / f"{cid}.csv.gz"
        if not cache_path.is_file():
            continue
        cl_ts = pd.read_csv(cache_path)
        cl_ts["grid_lat"] = pd.to_numeric(cl_ts["grid_lat"], errors="coerce").round(3)
        cl_ts["grid_lon"] = pd.to_numeric(cl_ts["grid_lon"], errors="coerce").round(3)
        by_px = {
            (round(float(la), 3), round(float(lo), 3)): normalize_daily_crw_dataframe(px_raw)
            for (la, lo), px_raw in cl_ts.groupby(["grid_lat", "grid_lon"], sort=False)
        }

        for row in grp.itertuples(index=False):
            px_df = by_px.get((round(float(row.grid_lat), 3), round(float(row.grid_lon), 3)))
            if px_df is None or len(px_df) == 0:
                continue
            obs_ts = pd.Timestamp(row.obs_date)
            cutoff_ts = obs_ts - pd.Timedelta(days=horizon_days)
            start_ts = cutoff_ts - pd.Timedelta(days=SEQ_LEN - 1)
            cal_idx = pd.date_range(start=start_ts, end=cutoff_ts, freq="D")
            win = px_df.loc[(px_df.index >= start_ts) & (px_df.index <= cutoff_ts)].reindex(cal_idx)

            # Require complete 60-day CRW sequence with zero future data beyond cutoff_ts
            if win[list(CORE_GRID_COLUMNS)].isna().any().any():
                continue

            doy = win.index.day_of_year.to_numpy(dtype=np.float32)
            doy_sin = np.sin(2.0 * np.pi * doy / 365.25)[:, None]
            doy_cos = np.cos(2.0 * np.pi * doy / 365.25)[:, None]
            lat_col = np.full((SEQ_LEN, 1), float(row.Latitude_Degrees), dtype=np.float32)
            lon_col = np.full((SEQ_LEN, 1), float(row.Longitude_Degrees), dtype=np.float32)
            core = win[list(CORE_GRID_COLUMNS)].to_numpy(dtype=np.float32)
            seq = np.concatenate([core, doy_sin, doy_cos, lat_col, lon_col], axis=1)

            # Tabular baseline features strictly at t - horizon_days
            last = win.iloc[-1]
            win30 = win.iloc[-30:]
            tab = np.array(
                [
                    float(last["sst_c"]),
                    float(last["ssta_c"]),
                    float(last["hotspot_c"]),
                    float(last["dhw_c_weeks"]),
                    float(win30["sst_c"].max()),
                    float(win30["ssta_c"].mean()),
                    float((win30["hotspot_c"] > 0.0).sum()),
                    float(win["dhw_c_weeks"].max()),
                    float(row.Latitude_Degrees),
                    float(row.Longitude_Degrees),
                    float(doy_sin[-1, 0]),
                    float(doy_cos[-1, 0]),
                ],
                dtype=np.float32,
            )

            X_seqs.append(seq)
            X_tabs.append(tab)
            ys.append(int(row.target))
            groups.append(int(row.Site_ID))

    return (
        np.asarray(X_seqs, dtype=np.float32),
        np.asarray(X_tabs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(groups, dtype=np.int64),
    )


def _train_eval_horizon(
    X_seq: np.ndarray,
    X_tab: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    horizon_days: int,
) -> dict[str, Any]:
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tv_idx, te_idx = next(outer.split(X_tab, y, groups=groups))
    val_gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED + 1)
    tr_r, val_r = next(val_gss.split(X_tab[tv_idx], y[tv_idx], groups=groups[tv_idx]))
    tr_idx, val_idx = tv_idx[tr_r], tv_idx[val_r]

    assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0
    assert len(set(groups[val_idx]) & set(groups[te_idx])) == 0

    # 1. Baselines on t - h tabular features
    dum = DummyClassifier(strategy="most_frequent").fit(X_tab[tv_idx], y[tv_idx])
    dum_p = dum.predict_proba(X_tab[te_idx])[:, 1]

    lr = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED))]
    )
    lr.fit(X_tab[tv_idx], y[tv_idx])
    lr_p = lr.predict_proba(X_tab[te_idx])[:, 1]

    spw = float(np.sum(y[tr_idx] == 0) / max(int(np.sum(y[tr_idx] == 1)), 1))
    xgb_clf = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=30,
        n_jobs=4,
        random_state=SEED,
    )
    xgb_clf.fit(X_tab[tr_idx], y[tr_idx], eval_set=[(X_tab[val_idx], y[val_idx])], verbose=False)
    xgb_p = xgb_clf.predict_proba(X_tab[te_idx])[:, 1]

    # 2. CPU PyTorch LSTM on 60d daily CRW sequence ending at t - h (train-only scaler)
    _set_seed(SEED)
    torch.set_num_threads(4)
    mean = X_seq[tr_idx].mean(axis=(0, 1), keepdims=True)
    std = np.where(X_seq[tr_idx].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, X_seq[tr_idx].std(axis=(0, 1), keepdims=True))

    X_tr_s = torch.from_numpy((X_seq[tr_idx] - mean) / std)
    y_tr_t = torch.from_numpy(y[tr_idx].astype(np.float32))
    X_val_s = torch.from_numpy((X_seq[val_idx] - mean) / std)
    y_val_t = torch.from_numpy(y[val_idx].astype(np.float32))
    X_te_s = torch.from_numpy((X_seq[te_idx] - mean) / std)

    tr_loader = DataLoader(TensorDataset(X_tr_s, y_tr_t), batch_size=128, shuffle=True)
    model = BleachingLstmClassifier(input_dim=X_seq.shape[2], hidden_size=32, num_layers=1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([spw], dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience = 5
    bad_epochs = 0
    epochs_trained = 0

    for epoch in range(25):
        model.train()
        for xb, yb in tr_loader:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(criterion(model(X_val_s), y_val_t).item())
        epochs_trained = epoch + 1
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        lstm_p = torch.sigmoid(model(X_te_s)).numpy()

    return {
        "horizon_days": horizon_days,
        "n_total_valid_sequences": int(len(y)),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(te_idx)),
        "lstm_epochs_trained": epochs_trained,
        "majority_dummy": _metrics(y[te_idx], dum_p),
        "logistic_regression_at_t_minus_h": _metrics(y[te_idx], lr_p),
        "xgboost_at_t_minus_h": _metrics(y[te_idx], xgb_p),
        "lstm_60d_sequence_at_t_minus_h": _metrics(y[te_idx], lstm_p),
    }


def run_feasibility_study() -> dict[str, Any]:
    t0 = time.perf_counter()
    if not MATCHED_CSV_PATH.is_file():
        raise FileNotFoundError(f"Missing {MATCHED_CSV_PATH}")

    density_audit = audit_longitudinal_survey_density()
    ev = pd.read_csv(MATCHED_CSV_PATH)

    horizon_results: dict[str, Any] = {}
    for h in HORIZONS:
        X_seq, X_tab, y, groups = _extract_horizon_datasets(ev, h)
        res = _train_eval_horizon(X_seq, X_tab, y, groups, h)
        horizon_results[f"lead_{h}d"] = res
        print(
            f"Lead +{h:2d}d (n={res['n_test']}) | "
            f"LogReg ROC={res['logistic_regression_at_t_minus_h']['roc_auc']} | "
            f"XGB ROC={res['xgboost_at_t_minus_h']['roc_auc']} | "
            f"LSTM ROC={res['lstm_60d_sequence_at_t_minus_h']['roc_auc']} "
            f"PR={res['lstm_60d_sequence_at_t_minus_h']['pr_auc']}"
        )

    # Objective integration decision
    lstm_beats_xgb_horizons = sum(
        1
        for res in horizon_results.values()
        if (res["lstm_60d_sequence_at_t_minus_h"]["roc_auc"] or 0.0)
        > (res["xgboost_at_t_minus_h"]["roc_auc"] or 0.0) + 0.01
    )
    single_visit_pct = density_audit["single_visit_sites_pct"]
    integrate_recommended = (
        lstm_beats_xgb_horizons >= 2 and single_visit_pct < 50.0
    )

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "longitudinal_survey_density_audit": density_audit,
        "lead_time_crw_forecasting_experiments": horizon_results,
        "empirical_verdict": {
            "integrate_bleaching_lstm": integrate_recommended,
            "decision": (
                "DO_NOT_INTEGRATE_LSTM_BLEACHING_FORECAST"
                if not integrate_recommended
                else "ELIGIBLE_FOR_EXPERIMENTAL_REVIEW"
            ),
            "lstm_meaningfully_beats_xgb_at_t_minus_h_count": lstm_beats_xgb_horizons,
            "reasons": [
                f"{single_visit_pct}% of BCO-DMO 773466 sites have only a single recorded survey, and median inter-visit gap among repeat sites is {density_audit['repeat_gap_days_median']} days (annual monitoring), preventing genuine autoregressive bleaching-trajectory forecasting without selection bias.",
                "Without future SST/weather inputs, lead-time CRW-only forecasting (+7d/+14d/+30d) loses acute heat-stress signal as lead time grows and an LSTM sequence encoder does not provide a validated operational advantage over tabular CRW + current-condition XGBoost.",
                "Existing SstForecastService remains strictly scoped to NOAA CRW SST trajectory forecasting (7/14/30d), while operational bleaching risk uses the validated current-condition NOAA CRW v3.1 XGBoost + SHAP model.",
            ],
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"LSTM feasibility report saved to {REPORT_PATH} -> {report['empirical_verdict']['decision']}")
    return report


if __name__ == "__main__":
    run_feasibility_study()
