"""Train & evaluate CPU XGBoost + TreeExplainer SHAP on BCO-DMO + NOAA CRW v3.1 matched data.

Imports the single shared training/inference feature contract from
``backend/app/services/noaa_crw_features.py``.

Saves model artifacts to ``models/v03/xgboost_noaa_crw/``:
- ``model.ubj`` (XGBoost universal binary JSON)
- ``feature_schema.json``
- ``preprocessing_config.json``
- ``manifest.json`` (SHA-256, dataset/ERDDAP provenance, eval summary)

Saves full benchmark, calibration, Indian-region subset, date-precision ablation,
and SHAP outputs to ``artifacts/v03/xgboost_noaa_crw/eval_metrics.json`` + PNG plots.

Usage:
    .venv/bin/python experiments/v03/xgboost_noaa_crw.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.noaa_crw_features import (  # noqa: E402
    CRW_ERDDAP_DATASET_ID,
    CRW_ERDDAP_PRODUCT_VERSION,
    CRW_GRID_ORIGIN_DEG,
    CRW_GRID_STEP_DEG,
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    LOOKBACK_DAYS,
    MIN_VALID_DAYS_7D,
    MIN_VALID_DAYS_30D,
    MIN_VALID_DAYS_84D,
    InsufficientHistoryError,
    NoOceanPixelDataError,
    compute_features_from_daily_series,
    get_feature_schema_payload,
)

MATCHED_CSV_PATH = REPO_ROOT / "datasets" / "v03" / "noaa_crw_matched_cache" / "matched_events.csv"
PARITY_SERIES_PATH = (
    REPO_ROOT / "datasets" / "v03" / "noaa_crw_matched_cache" / "parity_test_series.json"
)
MATCHING_AUDIT_PATH = (
    REPO_ROOT / "artifacts" / "v03" / "xgboost_noaa_crw" / "matching_audit.json"
)
MODEL_DIR = REPO_ROOT / "models" / "v03" / "xgboost_noaa_crw"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost_noaa_crw"

MODEL_UBJ_PATH = MODEL_DIR / "model.ubj"
FEATURE_SCHEMA_PATH = MODEL_DIR / "feature_schema.json"
PREPROC_CONFIG_PATH = MODEL_DIR / "preprocessing_config.json"
MANIFEST_PATH = MODEL_DIR / "manifest.json"
EVAL_JSON_PATH = ARTIFACT_DIR / "eval_metrics.json"

BLEACHING_THRESHOLD_PCT = 10.0
RANDOM_SEED = 42
N_JOBS = 4
MODEL_ID = "reefguard-xgb-noaa-crw-v31"

FORBIDDEN_LEAKAGE_COLUMNS = {
    "Percent_Bleaching",
    "Bleaching_Level",
    "Bleaching_Comments",
    "Sample_Comments",
    "Site_Comments",
    "Percent_Cover",
    "Substrate_Name",
    "Site_ID",
    "Sample_ID",
    "Reef_ID",
    "obs_date",
    "Date",
    "Date_Year",
    "target",
    "Data_Source",
    "Country_Name",
    "Realm_Name",
    "Ecoregion_Name",
    "CRW_BAA",
    "CRW_BAA_7D_MAX",
    "Temperature_Mean",
    "Temperature_Maximum",
    "SSTA_DHWMax",
    "TSA_DHWMax",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    pr = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    return {
        "n_samples": int(len(y_true)),
        "n_positive": int(np.sum(y_true == 1)),
        "positive_rate": round(float(np.mean(y_true)), 4) if len(y_true) > 0 else 0.0,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "positive_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "roc_auc": round(roc, 4) if roc is not None else None,
        "pr_auc": round(pr, 4) if pr is not None else None,
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10
) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    n_total = max(len(y_true), 1)
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins.append(
                {
                    "bin_lower": round(lo, 2),
                    "bin_upper": round(hi, 2),
                    "count": 0,
                    "mean_predicted_prob": None,
                    "observed_positive_rate": None,
                }
            )
        else:
            mean_p = float(np.mean(y_prob[mask]))
            obs_p = float(np.mean(y_true[mask]))
            ece += (cnt / n_total) * abs(mean_p - obs_p)
            bins.append(
                {
                    "bin_lower": round(lo, 2),
                    "bin_upper": round(hi, 2),
                    "count": cnt,
                    "mean_predicted_prob": round(mean_p, 4),
                    "observed_positive_rate": round(obs_p, 4),
                }
            )
    return {
        "n_bins": n_bins,
        "ece": round(float(ece), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "bins": bins,
    }


def _fit_baselines(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
) -> tuple[dict[str, dict[str, Any]], np.ndarray]:
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_prob = dummy.predict_proba(X_eval)[:, 1]

    logreg = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    logreg.fit(X_train, y_train)
    logreg_prob = logreg.predict_proba(X_eval)[:, 1]

    return {
        "majority_dummy": compute_classification_metrics(y_eval, dummy_prob),
        "logistic_regression": compute_classification_metrics(y_eval, logreg_prob),
    }, logreg_prob


def _fit_xgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    use_scale_pos_weight: bool = True,
    min_child_weight: int = 25,
    reg_lambda: float = 15.0,
    reg_alpha: float = 2.0,
) -> tuple[xgb.XGBClassifier, float]:
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    spw = float(n_neg / max(n_pos, 1)) if use_scale_pos_weight else 1.0

    model = xgb.XGBClassifier(
        n_estimators=800,
        max_depth=2,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        scale_pos_weight=spw,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=40,
        n_jobs=N_JOBS,
        random_state=RANDOM_SEED,
        missing=np.nan,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model, spw


def _aggregate_cv_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "accuracy",
        "precision",
        "recall",
        "positive_f1",
        "macro_f1",
        "roc_auc",
        "pr_auc",
        "brier_score",
    ]
    summary: dict[str, Any] = {"n_folds": len(fold_metrics)}
    for k in keys:
        vals = [m[k] for m in fold_metrics if m[k] is not None]
        if vals:
            summary[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            summary[f"{k}_std"] = round(float(np.std(vals)), 4)
        else:
            summary[f"{k}_mean"] = None
            summary[f"{k}_std"] = None
    return summary


def evaluate_site_grouped(ev: pd.DataFrame) -> dict[str, Any]:
    X = ev[FEATURE_NAMES]
    y = ev["target"].to_numpy()
    groups = ev["Site_ID"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    xgb_bal_folds: list[dict[str, Any]] = []
    xgb_unw_folds: list[dict[str, Any]] = []
    lr_folds: list[dict[str, Any]] = []
    dummy_folds: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=groups)):
        assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0
        inner_gss = GroupShuffleSplit(
            n_splits=1, test_size=0.15, random_state=RANDOM_SEED + fold_idx
        )
        sub_tr_rel, sub_val_rel = next(
            inner_gss.split(X.iloc[tr_idx], y[tr_idx], groups=groups[tr_idx])
        )
        sub_tr_idx = tr_idx[sub_tr_rel]
        sub_val_idx = tr_idx[sub_val_rel]
        assert len(set(groups[sub_tr_idx]) & set(groups[sub_val_idx])) == 0

        clf_bal, _ = _fit_xgb(
            X.iloc[sub_tr_idx], y[sub_tr_idx], X.iloc[sub_val_idx], y[sub_val_idx], use_scale_pos_weight=True
        )
        clf_unw, _ = _fit_xgb(
            X.iloc[sub_tr_idx], y[sub_tr_idx], X.iloc[sub_val_idx], y[sub_val_idx], use_scale_pos_weight=False
        )
        xgb_bal_folds.append(
            compute_classification_metrics(y[te_idx], clf_bal.predict_proba(X.iloc[te_idx])[:, 1])
        )
        xgb_unw_folds.append(
            compute_classification_metrics(y[te_idx], clf_unw.predict_proba(X.iloc[te_idx])[:, 1])
        )

        baselines, _ = _fit_baselines(X.iloc[tr_idx], y[tr_idx], X.iloc[te_idx], y[te_idx])
        dummy_folds.append(baselines["majority_dummy"])
        lr_folds.append(baselines["logistic_regression"])

    # Dedicated 80/20 site-grouped holdout (exported model)
    outer_gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    train_val_idx, test_idx = next(outer_gss.split(X, y, groups=groups))
    assert len(set(groups[train_val_idx]) & set(groups[test_idx])) == 0

    val_gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED + 1)
    tr_rel, val_rel = next(
        val_gss.split(X.iloc[train_val_idx], y[train_val_idx], groups=groups[train_val_idx])
    )
    train_idx = train_val_idx[tr_rel]
    val_idx = train_val_idx[val_rel]
    assert len(set(groups[train_idx]) & set(groups[val_idx])) == 0
    assert len(set(groups[train_idx]) & set(groups[test_idx])) == 0
    assert len(set(groups[val_idx]) & set(groups[test_idx])) == 0

    clf_balanced, spw = _fit_xgb(
        X.iloc[train_idx], y[train_idx], X.iloc[val_idx], y[val_idx], use_scale_pos_weight=True
    )
    clf_unweighted, _ = _fit_xgb(
        X.iloc[train_idx], y[train_idx], X.iloc[val_idx], y[val_idx], use_scale_pos_weight=False
    )

    xgb_bal_prob = clf_balanced.predict_proba(X.iloc[test_idx])[:, 1]
    xgb_unw_prob = clf_unweighted.predict_proba(X.iloc[test_idx])[:, 1]
    holdout_baselines, lr_prob = _fit_baselines(
        X.iloc[train_val_idx], y[train_val_idx], X.iloc[test_idx], y[test_idx]
    )

    return {
        "group_kfold_5": {
            "majority_dummy": _aggregate_cv_metrics(dummy_folds),
            "logistic_regression": _aggregate_cv_metrics(lr_folds),
            "xgboost_balanced": _aggregate_cv_metrics(xgb_bal_folds),
            "xgboost_unweighted": _aggregate_cv_metrics(xgb_unw_folds),
        },
        "site_holdout_80_20": {
            "train_events": int(len(train_idx)),
            "val_events": int(len(val_idx)),
            "test_events": int(len(test_idx)),
            "train_sites": int(len(set(groups[train_idx]))),
            "val_sites": int(len(set(groups[val_idx]))),
            "test_sites": int(len(set(groups[test_idx]))),
            "site_overlap_count": 0,
            "scale_pos_weight": round(spw, 4),
            "best_iteration": int(clf_balanced.best_iteration),
            "metrics": {
                "majority_dummy": holdout_baselines["majority_dummy"],
                "logistic_regression": holdout_baselines["logistic_regression"],
                "xgboost_balanced": compute_classification_metrics(y[test_idx], xgb_bal_prob),
                "xgboost_unweighted": compute_classification_metrics(y[test_idx], xgb_unw_prob),
            },
            "calibration": {
                "xgboost_balanced": compute_calibration_bins(y[test_idx], xgb_bal_prob),
                "xgboost_unweighted": compute_calibration_bins(y[test_idx], xgb_unw_prob),
                "logistic_regression": compute_calibration_bins(y[test_idx], lr_prob),
            },
        },
        "_artifacts": {
            "model_balanced": clf_balanced,
            "model_unweighted": clf_unweighted,
            "scale_pos_weight": spw,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
            "xgb_bal_prob": xgb_bal_prob,
            "xgb_unw_prob": xgb_unw_prob,
            "lr_prob": lr_prob,
        },
    }


def evaluate_chronological(ev: pd.DataFrame) -> dict[str, Any]:
    tr_mask = ev["Date_Year"] <= 2013
    val_mask = ev["Date_Year"].isin([2014, 2015])
    te_mask = ev["Date_Year"] >= 2016

    ev_tr = ev.loc[tr_mask]
    ev_val = ev.loc[val_mask]
    ev_te = ev.loc[te_mask]
    assert ev_tr["obs_date_dt"].max() < ev_val["obs_date_dt"].min()
    assert ev_val["obs_date_dt"].max() < ev_te["obs_date_dt"].min()

    train_val_sites = set(ev_tr["Site_ID"]) | set(ev_val["Site_ID"])
    ev_te_disjoint = ev.loc[te_mask & (~ev["Site_ID"].isin(train_val_sites))]
    assert len(train_val_sites & set(ev_te_disjoint["Site_ID"])) == 0

    X_tr, y_tr = ev_tr[FEATURE_NAMES], ev_tr["target"].to_numpy()
    X_val, y_val = ev_val[FEATURE_NAMES], ev_val["target"].to_numpy()
    X_te_all, y_te_all = ev_te[FEATURE_NAMES], ev_te["target"].to_numpy()
    X_te_disj, y_te_disj = ev_te_disjoint[FEATURE_NAMES], ev_te_disjoint["target"].to_numpy()

    clf_bal, spw = _fit_xgb(X_tr, y_tr, X_val, y_val, use_scale_pos_weight=True)
    clf_unw, _ = _fit_xgb(X_tr, y_tr, X_val, y_val, use_scale_pos_weight=False)

    X_tr_val = pd.concat([X_tr, X_val], axis=0)
    y_tr_val = np.concatenate([y_tr, y_val], axis=0)
    base_all, _ = _fit_baselines(X_tr_val, y_tr_val, X_te_all, y_te_all)
    base_disj, _ = _fit_baselines(X_tr_val, y_tr_val, X_te_disj, y_te_disj)

    return {
        "split_dates": {
            "train_range": f"{ev_tr['obs_date'].min()} .. {ev_tr['obs_date'].max()}",
            "val_range": f"{ev_val['obs_date'].min()} .. {ev_val['obs_date'].max()}",
            "test_range": f"{ev_te['obs_date'].min()} .. {ev_te['obs_date'].max()}",
            "train_events": int(len(ev_tr)),
            "val_events": int(len(ev_val)),
            "test_all_events": int(len(ev_te)),
            "test_site_disjoint_events": int(len(ev_te_disjoint)),
            "overlapping_sites_in_test_all": int(ev_te["Site_ID"].isin(train_val_sites).sum()),
            "scale_pos_weight": round(spw, 4),
            "best_iteration": int(clf_bal.best_iteration),
        },
        "test_all_ge_2016": {
            "majority_dummy": base_all["majority_dummy"],
            "logistic_regression": base_all["logistic_regression"],
            "xgboost_balanced": compute_classification_metrics(
                y_te_all, clf_bal.predict_proba(X_te_all)[:, 1]
            ),
            "xgboost_unweighted": compute_classification_metrics(
                y_te_all, clf_unw.predict_proba(X_te_all)[:, 1]
            ),
        },
        "test_site_disjoint_ge_2016": {
            "majority_dummy": base_disj["majority_dummy"],
            "logistic_regression": base_disj["logistic_regression"],
            "xgboost_balanced": compute_classification_metrics(
                y_te_disj, clf_bal.predict_proba(X_te_disj)[:, 1]
            ),
            "xgboost_unweighted": compute_classification_metrics(
                y_te_disj, clf_unw.predict_proba(X_te_disj)[:, 1]
            ),
        },
    }


def evaluate_indian_region_subset(
    ev: pd.DataFrame,
    holdout_artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate global model on held-out Indian-region sites + Indian-region site GroupKFold."""
    test_idx = holdout_artifacts["test_idx"]
    ev_test = ev.iloc[test_idx]
    ind_test_mask = ev_test["in_indian_region"].to_numpy()
    ev_ind_test = ev_test.loc[ind_test_mask]

    global_holdout_on_indian: dict[str, Any] | None = None
    if len(ev_ind_test) >= 10 and ev_ind_test["target"].nunique() > 1:
        y_ind_te = ev_ind_test["target"].to_numpy()
        p_bal = holdout_artifacts["xgb_bal_prob"][ind_test_mask]
        p_unw = holdout_artifacts["xgb_unw_prob"][ind_test_mask]
        p_lr = holdout_artifacts["lr_prob"][ind_test_mask]
        global_holdout_on_indian = {
            "n_events": int(len(ev_ind_test)),
            "n_sites": int(ev_ind_test["Site_ID"].nunique()),
            "n_positive": int(np.sum(y_ind_te == 1)),
            "logistic_regression": compute_classification_metrics(y_ind_te, p_lr),
            "xgboost_balanced": compute_classification_metrics(y_ind_te, p_bal),
            "xgboost_unweighted": compute_classification_metrics(y_ind_te, p_unw),
        }

    # Regional-only 5-fold GroupKFold(Site_ID) on all matched Indian-region events
    ev_ind = ev[ev["in_indian_region"]].reset_index(drop=True)
    regional_cv: dict[str, Any] | None = None
    if len(ev_ind) >= 30 and ev_ind["Site_ID"].nunique() >= 10:
        X_i = ev_ind[FEATURE_NAMES]
        y_i = ev_ind["target"].to_numpy()
        g_i = ev_ind["Site_ID"].to_numpy()
        gkf = GroupKFold(n_splits=5)
        xgb_folds, lr_folds, dum_folds = [], [], []
        for f_idx, (tr_i, te_i) in enumerate(gkf.split(X_i, y_i, groups=g_i)):
            in_gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED + f_idx)
            s_tr, s_val = next(in_gss.split(X_i.iloc[tr_i], y_i[tr_i], groups=g_i[tr_i]))
            clf_i, _ = _fit_xgb(
                X_i.iloc[tr_i[s_tr]],
                y_i[tr_i[s_tr]],
                X_i.iloc[tr_i[s_val]],
                y_i[tr_i[s_val]],
                min_child_weight=3,
                reg_lambda=2.0,
                reg_alpha=0.5,
            )
            xgb_folds.append(
                compute_classification_metrics(y_i[te_i], clf_i.predict_proba(X_i.iloc[te_i])[:, 1])
            )
            b_i, _ = _fit_baselines(X_i.iloc[tr_i], y_i[tr_i], X_i.iloc[te_i], y_i[te_i])
            dum_folds.append(b_i["majority_dummy"])
            lr_folds.append(b_i["logistic_regression"])
        regional_cv = {
            "n_events": int(len(ev_ind)),
            "n_sites": int(ev_ind["Site_ID"].nunique()),
            "n_positive": int(ev_ind["target"].sum()),
            "majority_dummy": _aggregate_cv_metrics(dum_folds),
            "logistic_regression": _aggregate_cv_metrics(lr_folds),
            "xgboost_balanced": _aggregate_cv_metrics(xgb_folds),
        }

    return {
        "bbox": {"lat_min": 4.0, "lat_max": 25.0, "lon_min": 65.0, "lon_max": 95.0},
        "total_indian_region_matched_events": int(len(ev_ind)),
        "total_indian_region_unique_sites": int(ev_ind["Site_ID"].nunique()),
        "total_indian_region_positive_events": int(ev_ind["target"].sum()),
        "india_country_only_events": int(ev["is_india_country"].sum()),
        "global_holdout_evaluated_on_unseen_indian_sites": global_holdout_on_indian,
        "indian_region_5fold_group_cv": regional_cv,
        "caveat": (
            "Indian-region subset (65..95E, 4..25N: Maldives, India, Sri Lanka, Bangladesh) "
            "has modest sample size (<200 events); per-fold and holdout metrics carry wide sampling "
            "variance and include both day-reported Reef Check/McClanahan and month-only Donner surveys."
        ),
    }


def evaluate_date_precision_and_missingness_ablation(
    ev: pd.DataFrame,
    holdout_artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Check sensitivity to month-only imputed dates (DD=15) and historical missingness."""
    ev_day_rep = ev[ev["date_precision"] == "day_reported"].reset_index(drop=True)
    X_dr = ev_day_rep[FEATURE_NAMES]
    y_dr = ev_day_rep["target"].to_numpy()
    g_dr = ev_day_rep["Site_ID"].to_numpy()

    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_SEED)
    tv_idx, te_idx = next(outer.split(X_dr, y_dr, groups=g_dr))
    val_gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED + 1)
    tr_r, val_r = next(val_gss.split(X_dr.iloc[tv_idx], y_dr[tv_idx], groups=g_dr[tv_idx]))
    tr_idx, val_idx = tv_idx[tr_r], tv_idx[val_r]

    clf_dr, _ = _fit_xgb(X_dr.iloc[tr_idx], y_dr[tr_idx], X_dr.iloc[val_idx], y_dr[val_idx])
    p_dr = clf_dr.predict_proba(X_dr.iloc[te_idx])[:, 1]
    base_dr, _ = _fit_baselines(X_dr.iloc[tv_idx], y_dr[tv_idx], X_dr.iloc[te_idx], y_dr[te_idx])

    # Also test global holdout model specifically on day_reported vs imputed subsets of test_idx
    test_idx = holdout_artifacts["test_idx"]
    ev_test = ev.iloc[test_idx]
    mask_dr_te = (ev_test["date_precision"] == "day_reported").to_numpy()
    mask_imp_te = ~mask_dr_te

    y_te = ev_test["target"].to_numpy()
    p_te = holdout_artifacts["xgb_bal_prob"]

    # Missing-data degradation ablation using real parity daily series
    missingness_ablation: list[dict[str, Any]] = []
    if PARITY_SERIES_PATH.is_file():
        samples = json.loads(PARITY_SERIES_PATH.read_text(encoding="utf-8"))
        booster = holdout_artifacts["model_balanced"].get_booster()
        for drop_days in (0, 10, 20, 30):
            accepted = 0
            rejected_hist = 0
            rejected_land = 0
            max_prob_shift = 0.0
            for s in samples:
                df_s = pd.DataFrame(s["daily_series"]).copy()
                if drop_days > 0 and len(df_s) > drop_days + 2:
                    # Drop non-current days uniformly from earlier history (preserving t and t-14 if possible)
                    rng = np.random.default_rng(RANDOM_SEED + drop_days)
                    cand_idx = np.arange(0, len(df_s) - 2)
                    drop_idx = rng.choice(cand_idx, size=min(drop_days, len(cand_idx)), replace=False)
                    df_s.loc[df_s.index[drop_idx], ["CRW_SST", "CRW_SSTANOMALY", "CRW_HOTSPOT", "CRW_DHW"]] = np.nan
                try:
                    feats = compute_features_from_daily_series(
                        df_s,
                        s["latitude_deg"],
                        s["longitude_deg"],
                        s["obs_date"],
                        today_utc=dt.date(2026, 12, 6),
                    )
                    accepted += 1
                    vec_full = np.array([[s["expected_features"][f] for f in FEATURE_NAMES]], dtype=np.float32)
                    vec_drop = np.array([[feats[f] for f in FEATURE_NAMES]], dtype=np.float32)
                    p0 = float(booster.predict(xgb.DMatrix(vec_full, feature_names=FEATURE_NAMES))[0])
                    p1 = float(booster.predict(xgb.DMatrix(vec_drop, feature_names=FEATURE_NAMES))[0])
                    max_prob_shift = max(max_prob_shift, abs(p1 - p0))
                except InsufficientHistoryError:
                    rejected_hist += 1
                except NoOceanPixelDataError:
                    rejected_land += 1
            missingness_ablation.append(
                {
                    "dropped_history_days": drop_days,
                    "n_samples_tested": len(samples),
                    "accepted": accepted,
                    "rejected_insufficient_history": rejected_hist,
                    "rejected_no_ocean_pixel": rejected_land,
                    "max_abs_probability_shift": round(max_prob_shift, 4) if accepted > 0 else None,
                }
            )

    return {
        "day_reported_only_retrained_80_20_holdout": {
            "n_total_day_reported": int(len(ev_day_rep)),
            "n_test_events": int(len(te_idx)),
            "logistic_regression": base_dr["logistic_regression"],
            "xgboost_balanced": compute_classification_metrics(y_dr[te_idx], p_dr),
        },
        "global_model_on_test_day_reported_slice": compute_classification_metrics(
            y_te[mask_dr_te], p_te[mask_dr_te]
        )
        if mask_dr_te.any()
        else None,
        "global_model_on_test_imputed_day15_slice": compute_classification_metrics(
            y_te[mask_imp_te], p_te[mask_imp_te]
        )
        if mask_imp_te.any()
        else None,
        "missing_history_ablation_on_parity_series": missingness_ablation,
    }


def _create_tree_explainer(booster: xgb.Booster) -> shap.TreeExplainer:
    try:
        return shap.TreeExplainer(booster)
    except ValueError:
        cfg = json.loads(booster.save_config())
        raw_bs = cfg["learner"]["learner_model_param"]["base_score"]
        if isinstance(raw_bs, str) and raw_bs.startswith("[") and raw_bs.endswith("]"):
            cfg["learner"]["learner_model_param"]["base_score"] = raw_bs.strip("[]")
            booster.load_config(json.dumps(cfg))
        return shap.TreeExplainer(booster)


def verify_shap_and_plot(
    ubj_path: Path,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    ev_test: pd.DataFrame,
    orig_model: xgb.XGBClassifier,
) -> dict[str, Any]:
    booster = xgb.Booster()
    booster.load_model(str(ubj_path))
    booster.set_param({"nthread": N_JOBS})

    dtest = xgb.DMatrix(X_test, feature_names=FEATURE_NAMES, missing=np.nan)
    reloaded_probs = booster.predict(dtest)
    orig_probs = orig_model.predict_proba(X_test)[:, 1]
    reload_max_diff = float(np.max(np.abs(reloaded_probs - orig_probs)))
    if reload_max_diff > 1e-5:
        raise RuntimeError(f".ubj reload probability mismatch: {reload_max_diff}")

    explainer = _create_tree_explainer(booster)
    shap_values = np.asarray(explainer.shap_values(X_test), dtype=np.float64)
    base_value = float(np.ravel(explainer.expected_value)[0])
    margins = booster.predict(dtest, output_margin=True)
    reconstructed = base_value + shap_values.sum(axis=1)
    additivity_errors = np.abs(reconstructed - margins)
    max_add_err = float(np.max(additivity_errors))
    mean_add_err = float(np.mean(additivity_errors))
    if max_add_err >= 1e-4:
        raise RuntimeError(f"SHAP additivity failed: max_err={max_add_err}")

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    mean_signed = np.mean(shap_values, axis=0)
    importance_rows = [
        {
            "feature": feat,
            "mean_abs_shap": round(float(mean_abs[i]), 5),
            "mean_signed_shap": round(float(mean_signed[i]), 5),
            "unit": FEATURE_DESCRIPTIONS[feat]["unit"],
            "description": FEATURE_DESCRIPTIONS[feat]["description"],
        }
        for i, feat in enumerate(FEATURE_NAMES)
    ]
    importance_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # 1. Summary Bar
    top_sorted = list(reversed(importance_rows[:12]))
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    ax.barh(
        [r["feature"] for r in top_sorted],
        [r["mean_abs_shap"] for r in top_sorted],
        color="#087F83",
    )
    ax.set_xlabel("Mean |SHAP value| (log-odds impact)")
    ax.set_title("NOAA CRW v3.1 Bleaching XGBoost Global Feature Importance (TreeExplainer)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(ARTIFACT_DIR / "shap_summary_bar.png")
    plt.close(fig)

    # 2. Beeswarm
    sample_n = min(1500, len(X_test))
    rng = np.random.default_rng(RANDOM_SEED)
    bee_idx = rng.choice(len(X_test), size=sample_n, replace=False)
    plt.figure(figsize=(9.0, 5.8), dpi=160)
    shap.summary_plot(
        shap_values[bee_idx],
        X_test.iloc[bee_idx],
        feature_names=FEATURE_NAMES,
        max_display=12,
        show=False,
    )
    plt.title("TreeExplainer SHAP Summary (Held-Out Site Test Sample, NOAA CRW v3.1)")
    plt.tight_layout()
    plt.savefig(ARTIFACT_DIR / "shap_beeswarm.png")
    plt.close()

    # 3. Waterfall plots
    pos_cands = np.where(y_test == 1)[0]
    neg_cands = np.where(y_test == 0)[0]
    high_idx = int(pos_cands[np.argmax(reloaded_probs[pos_cands])])
    low_idx = int(neg_cands[np.argmin(reloaded_probs[neg_cands])])

    for tag, idx, fname in [
        ("High-Risk Bleaching Sample", high_idx, "shap_waterfall_high_risk.png"),
        ("Low-Risk Sample", low_idx, "shap_waterfall_low_risk.png"),
    ]:
        exp_obj = shap.Explanation(
            values=shap_values[idx],
            base_values=base_value,
            data=X_test.iloc[idx].to_numpy(),
            feature_names=FEATURE_NAMES,
        )
        plt.figure(figsize=(9.0, 5.5), dpi=160)
        shap.plots.waterfall(exp_obj, max_display=10, show=False)
        meta = ev_test.iloc[idx]
        plt.title(
            f"{tag} · Site {int(meta['Site_ID'])} ({meta['obs_date']}) · "
            f"Bleaching={meta['Percent_Bleaching']:.1f}%, p={reloaded_probs[idx]:.3f}",
            fontsize=10,
        )
        plt.tight_layout()
        plt.savefig(ARTIFACT_DIR / fname)
        plt.close()

    return {
        "base_value": round(base_value, 6),
        "reload_probability_max_diff": reload_max_diff,
        "max_additivity_error": max_add_err,
        "mean_additivity_error": mean_add_err,
        "global_importance": importance_rows,
        "plots": {
            "summary_bar": "shap_summary_bar.png",
            "beeswarm": "shap_beeswarm.png",
            "waterfall_high_risk": "shap_waterfall_high_risk.png",
            "waterfall_low_risk": "shap_waterfall_low_risk.png",
        },
    }


def run_training_pipeline() -> dict[str, Any]:
    start_t = time.perf_counter()
    if not MATCHED_CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Missing matched dataset {MATCHED_CSV_PATH}. Run experiments/v03/bcodmo_noaa_crw_match.py first."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    overlap = set(FEATURE_NAMES) & FORBIDDEN_LEAKAGE_COLUMNS
    if overlap:
        raise RuntimeError(f"Leakage guard triggered: {overlap}")

    ev = pd.read_csv(MATCHED_CSV_PATH)
    ev["obs_date_dt"] = pd.to_datetime(ev["obs_date"])
    ev = ev.sort_values(["obs_date_dt", "Site_ID"], kind="mergesort").reset_index(drop=True)
    assert len(ev) == ev.groupby(["Site_ID", "obs_date"]).ngroups, "Duplicate (Site_ID, obs_date)!"

    site_eval = evaluate_site_grouped(ev)
    chrono_eval = evaluate_chronological(ev)
    holdout_arts = site_eval.pop("_artifacts")
    indian_eval = evaluate_indian_region_subset(ev, holdout_arts)
    ablation_eval = evaluate_date_precision_and_missingness_ablation(ev, holdout_arts)

    model: xgb.XGBClassifier = holdout_arts["model_balanced"]
    test_idx: np.ndarray = holdout_arts["test_idx"]
    # Slice booster strictly to [0 .. best_iteration] so loaded Booster & TreeExplainer match predict_proba()
    optimal_booster = model.get_booster()[: model.best_iteration + 1]
    optimal_booster.save_model(str(MODEL_UBJ_PATH))
    model_sha256 = _sha256_file(MODEL_UBJ_PATH)

    X_test = ev.iloc[test_idx][FEATURE_NAMES]
    y_test = ev.iloc[test_idx]["target"].to_numpy()
    ev_test = ev.iloc[test_idx]

    shap_summary = verify_shap_and_plot(MODEL_UBJ_PATH, X_test, y_test, ev_test, model)

    elapsed_s = round(time.perf_counter() - start_t, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    feature_schema = get_feature_schema_payload()
    FEATURE_SCHEMA_PATH.write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")

    preproc_config = {
        "model_id": MODEL_ID,
        "lookback_days": LOOKBACK_DAYS,
        "min_valid_days_84d": MIN_VALID_DAYS_84D,
        "min_valid_days_30d": MIN_VALID_DAYS_30D,
        "min_valid_days_7d": MIN_VALID_DAYS_7D,
        "grid_step_deg": CRW_GRID_STEP_DEG,
        "grid_origin_deg": CRW_GRID_ORIGIN_DEG,
        "decision_threshold": 0.5,
        "scale_pos_weight": round(float(holdout_arts["scale_pos_weight"]), 4),
        "missing_data_policy": "reject_land_pixel_future_date_or_insufficient_history",
        "feature_contract_module": "backend/app/services/noaa_crw_features.py",
    }
    PREPROC_CONFIG_PATH.write_text(json.dumps(preproc_config, indent=2), encoding="utf-8")

    matching_audit = (
        json.loads(MATCHING_AUDIT_PATH.read_text(encoding="utf-8"))
        if MATCHING_AUDIT_PATH.is_file()
        else {}
    )

    manifest = {
        "model_id": MODEL_ID,
        "model_format": "ubj",
        "model_filename": MODEL_UBJ_PATH.name,
        "model_sha256": model_sha256,
        "trained_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset": {
            "labels": "BCO-DMO 773466 v2 (global_bleaching_environmental.csv, CC-BY-4.0)",
            "environmental": "NOAA Coral Reef Watch v3.1 Daily 5 km Global via OceanWatch & PacIOOS ERDDAP",
            "erddap_server": "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km",
            "erddap_mirrors": [
                "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km",
                "https://oceanwatch.pifsc.noaa.gov/erddap/griddap/{CRW_sst_v3_1,CRW_sst_anom_v1_0,CRW_hs_v1_0,CRW_dhw_v1_0}",
            ],
            "erddap_dataset_id": CRW_ERDDAP_DATASET_ID,
            "erddap_product_version": CRW_ERDDAP_PRODUCT_VERSION,
            "erddap_variables": ["CRW_SST", "CRW_SSTANOMALY", "CRW_HOTSPOT", "CRW_DHW"],
            "matched_events": int(len(ev)),
            "matched_unique_sites": int(ev["Site_ID"].nunique()),
            "matched_csv_sha256": _sha256_file(MATCHED_CSV_PATH),
        },
        "task": {
            "name": "moderate_to_severe_bleaching_gte_10pct",
            "positive_class_definition": f"Percent_Bleaching >= {BLEACHING_THRESHOLD_PCT}%",
            "task_type": "current_condition_grid_cell_classification",
        },
        "feature_schema_file": FEATURE_SCHEMA_PATH.name,
        "preprocessing_config_file": PREPROC_CONFIG_PATH.name,
        "n_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "shap_base_value": shap_summary["base_value"],
        "shap_max_additivity_error": shap_summary["max_additivity_error"],
        "hyperparameters": {
            "n_estimators": 800,
            "best_iteration": site_eval["site_holdout_80_20"]["best_iteration"],
            "max_depth": 2,
            "learning_rate": 0.04,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "min_child_weight": 25,
            "reg_lambda": 15.0,
            "reg_alpha": 2.0,
            "scale_pos_weight": round(float(holdout_arts["scale_pos_weight"]), 4),
            "tree_method": "hist",
            "n_jobs": N_JOBS,
            "random_state": RANDOM_SEED,
        },
        "library_versions": {
            "xgboost": xgb.__version__,
            "shap": shap.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "limitations": [
            "Trained on BCO-DMO 773466 bleaching observations paired with 5 km NOAA CRW v3.1 satellite SST/HotSpot/DHW grid cells; satellite 5 km skin temperature is not an in-situ colony logger.",
            "Does not incorporate site benthic depth, wave exposure, turbidity, or local water quality.",
            "scale_pos_weight probabilities prioritize bleaching recall and are not calibrated clinical/ecological certainty.",
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    eval_payload: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "runtime_seconds": elapsed_s,
        "peak_rss_mb": peak_rss_mb,
        "dataset_summary": {
            "matched_events": int(len(ev)),
            "unique_sites": int(ev["Site_ID"].nunique()),
            "positive_events_gte_10pct": int(ev["target"].sum()),
            "positive_rate_pct": round(float(ev["target"].mean() * 100.0), 2),
            "matching_audit_summary": matching_audit.get("matching_outcomes"),
        },
        "site_grouped_evaluation": site_eval,
        "chronological_evaluation": chrono_eval,
        "indian_region_evaluation": indian_eval,
        "ablation_and_sensitivity": ablation_eval,
        "shap_verification": shap_summary,
    }
    EVAL_JSON_PATH.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    print("=== Site-Grouped 5-Fold CV (NOAA CRW v3.1) ===")
    for name, res in site_eval["group_kfold_5"].items():
        print(
            f"  {name:22s} | ROC-AUC={res['roc_auc_mean']}±{res['roc_auc_std']} | "
            f"PR-AUC={res['pr_auc_mean']} | MacroF1={res['macro_f1_mean']} | "
            f"PosF1={res['positive_f1_mean']} | Brier={res['brier_score_mean']}"
        )
    print("=== Site-Grouped 80/20 Holdout ===")
    for name, res in site_eval["site_holdout_80_20"]["metrics"].items():
        print(
            f"  {name:22s} | Acc={res['accuracy']:.4f} | P={res['precision']:.4f} R={res['recall']:.4f} | "
            f"MacroF1={res['macro_f1']:.4f} PosF1={res['positive_f1']:.4f} | "
            f"ROC-AUC={res['roc_auc']} PR-AUC={res['pr_auc']} Brier={res['brier_score']}"
        )
    print("=== Chronological >=2016 (Site-Disjoint) ===")
    for name, res in chrono_eval["test_site_disjoint_ge_2016"].items():
        print(
            f"  {name:22s} | Acc={res['accuracy']:.4f} | MacroF1={res['macro_f1']:.4f} | "
            f"ROC-AUC={res['roc_auc']} PR-AUC={res['pr_auc']} Brier={res['brier_score']}"
        )
    print(
        f"SHAP TreeExplainer OK | reload_max_diff={shap_summary['reload_probability_max_diff']:.2e} | "
        f"max_additivity_err={shap_summary['max_additivity_error']:.2e} | "
        f"elapsed={elapsed_s}s | peak_rss={peak_rss_mb} MB"
    )
    return eval_payload


if __name__ == "__main__":
    run_training_pipeline()
