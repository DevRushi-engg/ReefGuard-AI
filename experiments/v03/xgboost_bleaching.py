"""Train and evaluate a leak-free XGBoost coral bleaching model + TreeExplainer SHAP on BCO-DMO 773466.

Usage:
    .venv/bin/python experiments/v03/xgboost_bleaching.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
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

try:
    from experiments.v03.bcodmo_audit import (
        CSV_PATH,
        FULL_ARCHIVE_SUMMARY_COLUMNS,
        PROXY_AND_ID_COLUMNS,
        run_audit,
    )
except ImportError:
    from bcodmo_audit import (  # type: ignore[no-redef]
        CSV_PATH,
        FULL_ARCHIVE_SUMMARY_COLUMNS,
        PROXY_AND_ID_COLUMNS,
        run_audit,
    )

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "models" / "v03" / "xgboost"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "v03" / "xgboost"
MODEL_UBJ_PATH = MODEL_DIR / "model.ubj"
METADATA_JSON_PATH = MODEL_DIR / "metadata.json"
HELDOUT_SAMPLES_PATH = MODEL_DIR / "heldout_samples.json"
EVAL_JSON_PATH = ARTIFACT_DIR / "eval_metrics.json"

BLEACHING_THRESHOLD_PCT = 10.0
RANDOM_SEED = 42
N_JOBS = 4

NUMERIC_FEATURES = [
    "Latitude_Degrees",
    "Longitude_Degrees",
    "Distance_to_Shore",
    "Turbidity",
    "Cyclone_Frequency",
    "Depth_m",
    "Date_Month",
    "ClimSST",
    "Temperature_Kelvin",
    "Windspeed",
    "SSTA",
    "SSTA_Frequency",
    "SSTA_DHW",
    "TSA",
    "TSA_Frequency",
    "TSA_DHW",
]
EXPOSURE_CATEGORIES = ["Exposed", "Sheltered", "Sometimes"]
FEATURE_NAMES = NUMERIC_FEATURES + [f"Exposure_{cat}" for cat in EXPOSURE_CATEGORIES]

FEATURE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "Latitude_Degrees": {"unit": "deg_N", "description": "Site latitude"},
    "Longitude_Degrees": {"unit": "deg_E", "description": "Site longitude"},
    "Distance_to_Shore": {"unit": "m", "description": "Distance from shore"},
    "Turbidity": {"unit": "Kd490", "description": "MODIS optical turbidity index"},
    "Cyclone_Frequency": {"unit": "events", "description": "Historical tropical cyclone exposure count"},
    "Depth_m": {"unit": "m", "description": "Survey transect depth"},
    "Date_Month": {"unit": "1-12", "description": "Calendar month of survey"},
    "ClimSST": {"unit": "K", "description": "CoRTAD harmonic climatological SST"},
    "Temperature_Kelvin": {"unit": "K", "description": "CoRTAD weekly SST at observation"},
    "Windspeed": {"unit": "m/s", "description": "Surface wind speed"},
    "SSTA": {"unit": "deg_C", "description": "CoRTAD Sea Surface Temperature Anomaly"},
    "SSTA_Frequency": {"unit": "weeks", "description": "CoRTAD SSTA thermal stress frequency"},
    "SSTA_DHW": {"unit": "deg_C-weeks", "description": "CoRTAD SSTA Degree Heating Weeks"},
    "TSA": {"unit": "deg_C", "description": "CoRTAD Thermal Stress Anomaly"},
    "TSA_Frequency": {"unit": "weeks", "description": "CoRTAD TSA thermal stress frequency"},
    "TSA_DHW": {"unit": "deg_C-weeks", "description": "CoRTAD TSA Degree Heating Weeks"},
    "Exposure_Exposed": {"unit": "0|1", "description": "Wave exposure: Exposed"},
    "Exposure_Sheltered": {"unit": "0|1", "description": "Wave exposure: Sheltered"},
    "Exposure_Sometimes": {"unit": "0|1", "description": "Wave exposure: Sometimes"},
}


def build_event_dataset(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """Load BCO-DMO 773466 and deduplicate/aggregate strictly to unique (Site_ID, Date) events."""
    df = pd.read_csv(
        csv_path,
        na_values=["nd", "ND", "NA", ""],
        keep_default_na=True,
        low_memory=False,
    )
    df["Percent_Bleaching"] = pd.to_numeric(df["Percent_Bleaching"], errors="coerce")
    df = df.dropna(subset=["Percent_Bleaching", "Site_ID", "Date"]).copy()
    df["Date_Parsed"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date_Parsed"]).copy()

    agg_spec: dict[str, str] = {
        "Percent_Bleaching": "mean",
        "Date_Parsed": "first",
        "Date_Year": "first",
        "Ocean_Name": "first",
        "Country_Name": "first",
        "Ecoregion_Name": "first",
        "Exposure": "first",
    }
    for col in NUMERIC_FEATURES:
        if col == "Depth_m":
            agg_spec[col] = "mean"
        else:
            agg_spec[col] = "first"

    ev = df.groupby(["Site_ID", "Date"], as_index=False).agg(agg_spec)
    ev["target"] = (ev["Percent_Bleaching"] >= BLEACHING_THRESHOLD_PCT).astype(int)

    # Encode Exposure cleanly while preserving missingness if Exposure itself is NaN
    exp_missing = ev["Exposure"].isna()
    for cat in EXPOSURE_CATEGORIES:
        col_name = f"Exposure_{cat}"
        ev[col_name] = np.where(exp_missing, np.nan, (ev["Exposure"] == cat).astype(float))

    # Guard against accidental leakage columns in FEATURE_NAMES
    forbidden = set(PROXY_AND_ID_COLUMNS) | set(FULL_ARCHIVE_SUMMARY_COLUMNS) | {
        "Date",
        "Date_Year",
        "Date_Parsed",
        "target",
    }
    overlap = set(FEATURE_NAMES) & forbidden
    if overlap:
        raise RuntimeError(f"Leakage guard triggered! Forbidden columns in features: {overlap}")

    ev = ev.sort_values(["Date_Parsed", "Site_ID"], kind="mergesort").reset_index(drop=True)
    return ev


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
        "positive_rate": round(float(np.mean(y_true)), 4),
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


def _fit_baselines(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
) -> dict[str, dict[str, Any]]:
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_prob = dummy.predict_proba(X_eval)[:, 1]

    logreg = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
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
    }


def _fit_xgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    use_scale_pos_weight: bool = True,
) -> tuple[xgb.XGBClassifier, float]:
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    spw = float(n_neg / max(n_pos, 1)) if use_scale_pos_weight else 1.0

    model = xgb.XGBClassifier(
        n_estimators=800,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=1.5,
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
        summary[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        summary[f"{k}_std"] = round(float(np.std(vals)), 4)
    return summary


def evaluate_site_grouped(ev: pd.DataFrame) -> dict[str, Any]:
    """Evaluate 5-fold GroupKFold by Site_ID plus held-out 80/20 site-grouped split."""
    X = ev[FEATURE_NAMES]
    y = ev["target"].to_numpy()
    groups = ev["Site_ID"].to_numpy()

    # 5-fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    xgb_folds: list[dict[str, Any]] = []
    lr_folds: list[dict[str, Any]] = []
    dummy_folds: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=groups)):
        tr_sites = set(groups[tr_idx])
        te_sites = set(groups[te_idx])
        assert len(tr_sites & te_sites) == 0, f"Site leakage in GroupKFold fold {fold_idx}"

        # Inner group split for early stopping inside train fold only
        inner_gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_SEED + fold_idx)
        sub_tr_rel, sub_val_rel = next(
            inner_gss.split(X.iloc[tr_idx], y[tr_idx], groups=groups[tr_idx])
        )
        sub_tr_idx = tr_idx[sub_tr_rel]
        sub_val_idx = tr_idx[sub_val_rel]
        assert len(set(groups[sub_tr_idx]) & set(groups[sub_val_idx])) == 0

        clf, _ = _fit_xgb(X.iloc[sub_tr_idx], y[sub_tr_idx], X.iloc[sub_val_idx], y[sub_val_idx])
        xgb_prob = clf.predict_proba(X.iloc[te_idx])[:, 1]
        xgb_folds.append(compute_classification_metrics(y[te_idx], xgb_prob))

        baselines = _fit_baselines(X.iloc[tr_idx], y[tr_idx], X.iloc[te_idx], y[te_idx])
        dummy_folds.append(baselines["majority_dummy"])
        lr_folds.append(baselines["logistic_regression"])

    # Dedicated 80/20 site-grouped holdout (also produces the exported artifact model)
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

    xgb_test_prob = clf_balanced.predict_proba(X.iloc[test_idx])[:, 1]
    xgb_unweighted_prob = clf_unweighted.predict_proba(X.iloc[test_idx])[:, 1]
    holdout_baselines = _fit_baselines(
        X.iloc[train_val_idx], y[train_val_idx], X.iloc[test_idx], y[test_idx]
    )

    return {
        "group_kfold_5": {
            "xgb_balanced": _aggregate_cv_metrics(xgb_folds),
            "logistic_regression": _aggregate_cv_metrics(lr_folds),
            "majority_dummy": _aggregate_cv_metrics(dummy_folds),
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
                "xgboost_balanced": compute_classification_metrics(y[test_idx], xgb_test_prob),
                "xgboost_unweighted_calibration_ref": compute_classification_metrics(
                    y[test_idx], xgb_unweighted_prob
                ),
            },
        },
        "_artifacts": {
            "model": clf_balanced,
            "scale_pos_weight": spw,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
        },
    }


def evaluate_chronological(ev: pd.DataFrame) -> dict[str, Any]:
    """Evaluate strictly chronological split: <=2013 train, 2014-2015 val, >=2016 test."""
    tr_mask = ev["Date_Year"] <= 2013
    val_mask = ev["Date_Year"].isin([2014, 2015])
    te_mask = ev["Date_Year"] >= 2016

    ev_tr = ev.loc[tr_mask]
    ev_val = ev.loc[val_mask]
    ev_te = ev.loc[te_mask]
    assert ev_tr["Date_Parsed"].max() < ev_val["Date_Parsed"].min()
    assert ev_val["Date_Parsed"].max() < ev_te["Date_Parsed"].min()

    train_val_sites = set(ev_tr["Site_ID"]) | set(ev_val["Site_ID"])
    te_disjoint_mask = te_mask & (~ev["Site_ID"].isin(train_val_sites))
    ev_te_disjoint = ev.loc[te_disjoint_mask]
    assert len(train_val_sites & set(ev_te_disjoint["Site_ID"])) == 0

    X_tr, y_tr = ev_tr[FEATURE_NAMES], ev_tr["target"].to_numpy()
    X_val, y_val = ev_val[FEATURE_NAMES], ev_val["target"].to_numpy()
    X_te_all, y_te_all = ev_te[FEATURE_NAMES], ev_te["target"].to_numpy()
    X_te_disj, y_te_disj = ev_te_disjoint[FEATURE_NAMES], ev_te_disjoint["target"].to_numpy()

    clf, spw = _fit_xgb(X_tr, y_tr, X_val, y_val, use_scale_pos_weight=True)
    prob_all = clf.predict_proba(X_te_all)[:, 1]
    prob_disj = clf.predict_proba(X_te_disj)[:, 1]

    X_tr_val = pd.concat([X_tr, X_val], axis=0)
    y_tr_val = np.concatenate([y_tr, y_val], axis=0)
    base_all = _fit_baselines(X_tr_val, y_tr_val, X_te_all, y_te_all)
    base_disj = _fit_baselines(X_tr_val, y_tr_val, X_te_disj, y_te_disj)

    return {
        "split_dates": {
            "train_range": f"{ev_tr['Date'].min()} .. {ev_tr['Date'].max()}",
            "val_range": f"{ev_val['Date'].min()} .. {ev_val['Date'].max()}",
            "test_range": f"{ev_te['Date'].min()} .. {ev_te['Date'].max()}",
            "train_events": int(len(ev_tr)),
            "val_events": int(len(ev_val)),
            "test_all_events": int(len(ev_te)),
            "test_site_disjoint_events": int(len(ev_te_disjoint)),
            "overlapping_sites_in_test_all": int(ev_te["Site_ID"].isin(train_val_sites).sum()),
            "scale_pos_weight": round(spw, 4),
            "best_iteration": int(clf.best_iteration),
        },
        "test_all_2016_2020": {
            "majority_dummy": base_all["majority_dummy"],
            "logistic_regression": base_all["logistic_regression"],
            "xgboost_balanced": compute_classification_metrics(y_te_all, prob_all),
        },
        "test_site_disjoint_2016_2020": {
            "majority_dummy": base_disj["majority_dummy"],
            "logistic_regression": base_disj["logistic_regression"],
            "xgboost_balanced": compute_classification_metrics(y_te_disj, prob_disj),
        },
    }


def load_booster_for_shap(ubj_path: Path) -> xgb.Booster:
    """Load saved .ubj XGBoost model and sanitize base_score if needed for SHAP."""
    booster = xgb.Booster()
    booster.load_model(str(ubj_path))
    return booster


def _create_tree_explainer(booster: xgb.Booster) -> shap.TreeExplainer:
    try:
        return shap.TreeExplainer(booster)
    except ValueError:
        # Guard against bracketed base_score string serialization in some xgboost/shap pairs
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
    """Reload .ubj from disk, verify prediction + TreeExplainer SHAP additivity, and render plots."""
    booster = load_booster_for_shap(ubj_path)
    booster.set_param({"nthread": N_JOBS})

    dtest = xgb.DMatrix(X_test, feature_names=FEATURE_NAMES, missing=np.nan)
    reloaded_probs = booster.predict(dtest)
    orig_probs = orig_model.predict_proba(X_test)[:, 1]
    reload_max_diff = float(np.max(np.abs(reloaded_probs - orig_probs)))
    if reload_max_diff > 1e-5:
        raise RuntimeError(f".ubj reload probability mismatch: max diff {reload_max_diff}")

    explainer = _create_tree_explainer(booster)
    # Note: In xgboost 3.2.0 + shap 0.51.0, TreeExplainer.expected_value is initialized
    # lazily from XGBoost's native pred_contribs bias during shap_values() (before that
    # call it holds [0.] from '[5E-1]' config). Always read expected_value AFTER shap_values().
    shap_values = np.asarray(explainer.shap_values(X_test), dtype=np.float64)
    base_value = float(np.ravel(explainer.expected_value)[0])
    margins = booster.predict(dtest, output_margin=True)
    reconstructed_margins = base_value + shap_values.sum(axis=1)
    additivity_errors = np.abs(reconstructed_margins - margins)
    max_additivity_error = float(np.max(additivity_errors))
    mean_additivity_error = float(np.mean(additivity_errors))
    if max_additivity_error > 1e-3:
        raise RuntimeError(f"SHAP additivity check failed: max error {max_additivity_error}")

    # Global mean |SHAP| feature importance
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

    # 1. Global Mean |SHAP| Bar Plot
    top_sorted = list(reversed(importance_rows[:12]))
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    ax.barh(
        [r["feature"] for r in top_sorted],
        [r["mean_abs_shap"] for r in top_sorted],
        color="#087F83",
    )
    ax.set_xlabel("Mean |SHAP value| (log-odds impact)")
    ax.set_title("BCO-DMO 773466 XGBoost Global Feature Importance (TreeExplainer SHAP)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    bar_path = ARTIFACT_DIR / "shap_summary_bar.png"
    fig.savefig(bar_path)
    plt.close(fig)

    # 2. Global SHAP Beeswarm Plot (bounded sample for clarity & fast rendering)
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
    plt.title("TreeExplainer SHAP Summary (Held-Out Site Test Sample)")
    plt.tight_layout()
    bee_path = ARTIFACT_DIR / "shap_beeswarm.png"
    plt.savefig(bee_path)
    plt.close()

    # 3. Waterfall plots for one high-risk positive and one low-risk negative held-out sample
    pos_candidates = np.where(y_test == 1)[0]
    neg_candidates = np.where(y_test == 0)[0]
    high_idx = int(pos_candidates[np.argmax(reloaded_probs[pos_candidates])])
    low_idx = int(neg_candidates[np.argmin(reloaded_probs[neg_candidates])])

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
        row_meta = ev_test.iloc[idx]
        plt.title(
            f"{tag} · Site {int(row_meta['Site_ID'])} ({row_meta['Date']}) · "
            f"Bleaching={row_meta['Percent_Bleaching']:.1f}%, p={reloaded_probs[idx]:.3f}",
            fontsize=10,
        )
        plt.tight_layout()
        plt.savefig(ARTIFACT_DIR / fname)
        plt.close()

    # Build curated held-out sample vectors for interactive research UI/API
    # Include high-risk, low-risk, borderline, and missing-Depth_m samples
    missing_depth_candidates = np.where(X_test["Depth_m"].isna().to_numpy())[0]
    chosen_indices: list[int] = [high_idx, low_idx]
    if len(missing_depth_candidates) > 0:
        chosen_indices.append(int(missing_depth_candidates[0]))
    # Add diverse quantiles across predicted probability
    order = np.argsort(reloaded_probs)
    for q in np.linspace(0.05, 0.95, 18):
        cand = int(order[int(q * (len(order) - 1))])
        if cand not in chosen_indices:
            chosen_indices.append(cand)
    chosen_indices = chosen_indices[:20]

    heldout_samples: list[dict[str, Any]] = []
    for i in chosen_indices:
        row_meta = ev_test.iloc[i]
        feats_clean: dict[str, float | None] = {}
        for feat in FEATURE_NAMES:
            val = X_test.iloc[i][feat]
            feats_clean[feat] = None if pd.isna(val) else round(float(val), 4)
        heldout_samples.append(
            {
                "sample_id": f"site-{int(row_meta['Site_ID'])}-{row_meta['Date']}",
                "site_id": int(row_meta["Site_ID"]),
                "date": str(row_meta["Date"]),
                "ocean_name": str(row_meta["Ocean_Name"]) if pd.notna(row_meta["Ocean_Name"]) else None,
                "country_name": str(row_meta["Country_Name"]) if pd.notna(row_meta["Country_Name"]) else None,
                "observed_percent_bleaching": round(float(row_meta["Percent_Bleaching"]), 2),
                "observed_label": int(y_test[i]),
                "features": feats_clean,
            }
        )
    HELDOUT_SAMPLES_PATH.write_text(json.dumps(heldout_samples, indent=2), encoding="utf-8")

    return {
        "base_value": round(base_value, 6),
        "reload_probability_max_diff": reload_max_diff,
        "max_additivity_error": max_additivity_error,
        "mean_additivity_error": mean_additivity_error,
        "global_importance": importance_rows,
        "plots": {
            "summary_bar": "shap_summary_bar.png",
            "beeswarm": "shap_beeswarm.png",
            "waterfall_high_risk": "shap_waterfall_high_risk.png",
            "waterfall_low_risk": "shap_waterfall_low_risk.png",
        },
        "heldout_sample_count": len(heldout_samples),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_training_pipeline() -> dict[str, Any]:
    start_t = time.perf_counter()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    if not CSV_PATH.is_file():
        run_audit(use_cached=False)
    elif not (ARTIFACT_DIR / "bcodmo_audit.json").is_file():
        run_audit(use_cached=True)

    ev = build_event_dataset(CSV_PATH)
    site_eval = evaluate_site_grouped(ev)
    chrono_eval = evaluate_chronological(ev)

    artifacts = site_eval.pop("_artifacts")
    model: xgb.XGBClassifier = artifacts["model"]
    test_idx: np.ndarray = artifacts["test_idx"]

    # Save strictly as .ubj (never pickle)
    model.get_booster().save_model(str(MODEL_UBJ_PATH))
    model_sha256 = _sha256_file(MODEL_UBJ_PATH)

    X_test = ev.iloc[test_idx][FEATURE_NAMES]
    y_test = ev.iloc[test_idx]["target"].to_numpy()
    ev_test = ev.iloc[test_idx]

    shap_summary = verify_shap_and_plot(MODEL_UBJ_PATH, X_test, y_test, ev_test, model)

    elapsed_s = round(time.perf_counter() - start_t, 2)
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    metadata: dict[str, Any] = {
        "model_id": "reefguard-xgb-bcodmo-773466",
        "model_format": "ubj",
        "model_filename": MODEL_UBJ_PATH.name,
        "model_sha256": model_sha256,
        "trained_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset": "BCO-DMO 773466 v2 (global_bleaching_environmental.csv)",
        "dataset_license": "CC-BY-4.0",
        "task": {
            "name": "moderate_to_severe_bleaching_gte_10pct",
            "positive_class_definition": f"Percent_Bleaching >= {BLEACHING_THRESHOLD_PCT}% (deduplicated (Site_ID, Date) mean)",
            "negative_class_definition": f"Percent_Bleaching < {BLEACHING_THRESHOLD_PCT}%",
            "task_type": "retrospective_current_condition_classification",
        },
        "feature_names": FEATURE_NAMES,
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "n_features": len(FEATURE_NAMES),
        "missing_value_handling": "Native XGBoost hist missing-branch routing (NaN preserved, no test-set imputation)",
        "imbalance_handling": {
            "method": "scale_pos_weight = n_neg_train / n_pos_train",
            "scale_pos_weight": round(float(artifacts["scale_pos_weight"]), 4),
        },
        "hyperparameters": {
            "n_estimators": 800,
            "best_iteration": site_eval["site_holdout_80_20"]["best_iteration"],
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_lambda": 1.5,
            "tree_method": "hist",
            "n_jobs": N_JOBS,
            "random_state": RANDOM_SEED,
        },
        "shap_base_value": shap_summary["base_value"],
        "library_versions": {
            "xgboost": xgb.__version__,
            "shap": shap.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "live_integration_allowed": False,
        "live_integration_gate": "RESEARCH_EVALUATION_MODULE_ONLY",
    }
    METADATA_JSON_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_payload: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runtime_seconds": elapsed_s,
        "peak_rss_mb": peak_rss_mb,
        "dataset_summary": {
            "deduplicated_events": int(len(ev)),
            "unique_sites": int(ev["Site_ID"].nunique()),
            "positive_events_gte_10pct": int(ev["target"].sum()),
            "positive_rate_pct": round(float(ev["target"].mean() * 100.0), 2),
        },
        "split_methodology": {
            "deduplication": "Aggregated raw multi-substrate/multi-transect rows to unique (Site_ID, Date) events.",
            "proxy_exclusion": "Excluded Percent_Bleaching, Bleaching_Level, comments, Percent_Cover, Substrate_Name, IDs, and 1982-2020 full-archive summary columns.",
            "site_grouped": "5-fold GroupKFold by Site_ID + 80/20 Site_ID-grouped holdout (0 overlapping sites).",
            "chronological": "Train <=2013, Val 2014-2015, Test >=2016 (reported both on all >=2016 events and strictly site-disjoint >=2016 unseen sites).",
        },
        "site_grouped_evaluation": site_eval,
        "chronological_evaluation": chrono_eval,
        "shap_verification": shap_summary,
        "live_integration_gate": {
            "live_integration_allowed": False,
            "status": "Research Evaluation Module Only (Not connected to live Indian NOAA Virtual Stations)",
            "reason": (
                "Live Indian NOAA .txt feeds lack site benthic fields (Depth_m, Exposure, Turbidity, "
                "Cyclone_Frequency, Distance_to_Shore, Windspeed) and use 5 km 90th-percentile HotSpot "
                "metrics (°C) incompatible with CoRTAD 4 km weekly Kelvin/TSA/SSTA predictors. "
                "Additionally, SHAP analysis reveals informative Depth_m missingness in BCO-DMO 773466 "
                "(69.2% bleaching when Depth_m is NaN vs 24.8% when recorded, reflecting survey-network "
                "reporting bias), so missing depth on live stations would severely bias predictions."
            ),
        },
    }
    EVAL_JSON_PATH.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    print("=== Site-Grouped 5-Fold CV ===")
    for name, res in site_eval["group_kfold_5"].items():
        print(
            f"  {name:20s} | ROC-AUC={res['roc_auc_mean']:.4f}±{res['roc_auc_std']:.4f} | "
            f"PR-AUC={res['pr_auc_mean']:.4f} | MacroF1={res['macro_f1_mean']:.4f} | "
            f"PosF1={res['positive_f1_mean']:.4f} | Brier={res['brier_score_mean']:.4f}"
        )
    print("=== Site-Grouped 80/20 Holdout ===")
    for name, res in site_eval["site_holdout_80_20"]["metrics"].items():
        print(
            f"  {name:34s} | Acc={res['accuracy']:.4f} | P={res['precision']:.4f} R={res['recall']:.4f} | "
            f"MacroF1={res['macro_f1']:.4f} PosF1={res['positive_f1']:.4f} | "
            f"ROC-AUC={res['roc_auc']} PR-AUC={res['pr_auc']} Brier={res['brier_score']}"
        )
    print("=== Chronological >=2016 (Site-Disjoint Unseen Sites) ===")
    for name, res in chrono_eval["test_site_disjoint_2016_2020"].items():
        print(
            f"  {name:20s} | Acc={res['accuracy']:.4f} | P={res['precision']:.4f} R={res['recall']:.4f} | "
            f"MacroF1={res['macro_f1']:.4f} PosF1={res['positive_f1']:.4f} | "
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
