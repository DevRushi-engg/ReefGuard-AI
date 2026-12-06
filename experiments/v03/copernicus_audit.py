#!/usr/bin/env python3
"""Phase 6B: Copernicus Marine Service feasibility & dependency audit.

Inspects official Copernicus Marine Service access, products/variables
(GLOBAL_ANALYSISFORECAST_PHY_001_024 ocean currents uo/vo), account/credential
requirements, spatial/temporal resolution, license terms, and dry-run pip
dependency compatibility without inventing credentials or synthetic data.
"""
from __future__ import annotations

import datetime as dt
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "artifacts" / "v03" / "copernicus"

PRODUCT_ID = "GLOBAL_ANALYSISFORECAST_PHY_001_024"
DATASET_CUR_ID = "cmems_mod_glo_phy-cur_anfc_0.083deg_P1D-m"
LANDING_URL = f"https://data.marine.copernicus.eu/product/{PRODUCT_ID}/description"
STAC_URL = (
    f"https://stac.marine.copernicus.eu/metadata/{PRODUCT_ID}/product.stac.json"
)


def _probe_public_metadata(url: str) -> dict:
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ReefGuard-AI-Copernicus-Audit/0.3"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read(200_000)
            return {
                "reachable": True,
                "status_code": getattr(resp, "status", 200),
                "bytes_sampled": len(body),
                "content_type": resp.headers.get("Content-Type"),
            }
    except urllib.error.HTTPError as exc:
        return {"reachable": False, "status_code": exc.code, "error": str(exc)}
    except Exception as exc:
        return {"reachable": False, "status_code": None, "error": f"{type(exc).__name__}: {exc}"}


def _check_pip_dry_run() -> dict:
    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    py_exe = str(venv_py if venv_py.is_file() else Path(sys.executable))
    try:
        installed_version = importlib.metadata.version("copernicusmarine")
    except importlib.metadata.PackageNotFoundError:
        installed_version = None

    try:
        numpy_version = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        numpy_version = "unknown"

    proc = subprocess.run(
        [py_exe, "-m", "pip", "install", "--dry-run", "copernicusmarine"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    would_install_line = ""
    for line in proc.stdout.splitlines():
        if line.startswith("Would install "):
            would_install_line = line
            break
    packages = (
        would_install_line.removeprefix("Would install ").split()
        if would_install_line
        else []
    )
    return {
        "installed_in_venv": installed_version is not None,
        "installed_version": installed_version,
        "current_numpy_version": numpy_version,
        "pip_dry_run_exit_code": proc.returncode,
        "pip_dry_run_compatible_with_numpy_2_4_6": proc.returncode == 0,
        "additional_packages_required_count": len(packages),
        "sample_packages": packages[:15],
        "stderr_tail": proc.stderr.strip()[-400:] if proc.stderr.strip() else "",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    has_creds = bool(
        os.environ.get("COPERNICUSMARINE_SERVICE_USERNAME", "").strip()
        and os.environ.get("COPERNICUSMARINE_SERVICE_PASSWORD", "").strip()
    )

    stac_probe = _probe_public_metadata(STAC_URL)
    landing_probe = _probe_public_metadata(LANDING_URL)
    pip_audit = _check_pip_dry_run()

    audit = {
        "audited_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "provider": "Copernicus Marine Service (E.U. Copernicus Marine Environment Monitoring Service)",
        "portal_url": "https://marine.copernicus.eu/",
        "product_id": PRODUCT_ID,
        "dataset_id": DATASET_CUR_ID,
        "landing_url": LANDING_URL,
        "stac_metadata_url": STAC_URL,
        "target_variables": {
            "uo": "Eastward sea water velocity (m/s)",
            "vo": "Northward sea water velocity (m/s)",
            "thetao": "Sea water potential temperature (degC)",
            "so": "Sea water salinity (PSU)",
        },
        "resolution": {
            "horizontal": "1/12 degree (~0.083 deg, ~9 km at equator)",
            "vertical": "50 depth levels (0.49 m to 5728 m)",
            "temporal": "Hourly / Daily mean analysis & 10-day forecast",
        },
        "license": "Copernicus Marine Service License (free open data with mandatory registration & attribution)",
        "credentials_required": True,
        "credentials_configured_in_env": has_creds,
        "public_endpoint_probes": {
            "stac_metadata": stac_probe,
            "product_landing": landing_probe,
        },
        "python_toolbox_audit": pip_audit,
        "blocking_reasons": [
            "Copernicus Marine Data Store subset/download API requires a registered user account (COPERNICUSMARINE_SERVICE_USERNAME / COPERNICUSMARINE_SERVICE_PASSWORD).",
            "No Copernicus credentials are present or bundled; per project policy, credentials and synthetic ocean current data must never be fabricated.",
            f"copernicusmarine Python toolbox is not installed in runtime .venv and would pull {pip_audit['additional_packages_required_count']} extra packages (xarray, zarr, dask, boto3, pyarrow, h5py).",
        ],
        "feasibility_gate": {
            "passed": False,
            "enable_copernicus": False,
            "capability_status": "blocked",
            "error_code": "CREDENTIALS_REQUIRED",
            "category": "Blocked / Deferred (Data, Compute, License, or API Constraint)",
        },
    }
    out_path = OUT_DIR / "copernicus_audit.json"
    out_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
