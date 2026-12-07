"""Application configuration with repo-root path and HF environment ordering."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def resolve_repo_root() -> Path:
    override = os.environ.get("REEFGUARD_ROOT", "").strip()
    if override:
        return Path(override).resolve()
    return Path(__file__).resolve().parents[2]


def _running_under_pytest() -> bool:
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules


REPO_ROOT: Path = resolve_repo_root()
ENV_FILE: Path = REPO_ROOT / ".env"
if ENV_FILE.is_file() and not _running_under_pytest():
    load_dotenv(ENV_FILE, override=False)


def _resolve_repo_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=None if _running_under_pytest() else (str(ENV_FILE) if ENV_FILE.is_file() else None),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = Field(default="development")
    reefguard_version: str = Field(default="0.1.0")
    database_url: str = Field(
        default="postgresql+psycopg://reefguard:change-me@127.0.0.1:5432/reefguard"
    )
    data_dir: Path = Field(default=Path("./artifacts"))
    hf_home: Path = Field(default=Path("./models/hf-cache"))

    model_device: str = Field(default="cpu")
    health_model_id: str = Field(
        default="NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1"
    )
    health_model_revision: str = Field(
        default="678da240bd46d5a00d5d0f26cd5e4e129685ca71"
    )
    health_model_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    segmentation_model_id: str = Field(
        default="EPFL-ECEO/segformer-b2-finetuned-coralscapes-1024-1024"
    )
    segmentation_model_revision: str = Field(
        default="c4bf10da31d01e6d628da7febec9dc52f8c708e4"
    )
    enable_segmentation: bool = Field(default=True)
    segmentation_max_dim: int = Field(default=1024, ge=256, le=2048)
    enable_report_export: bool = Field(default=True)
    model_offline: bool = Field(default=False)
    skip_model_load: bool = Field(default=False)

    # v0.3 additive capability flags & model/artifact paths
    enable_preprocessing: bool = Field(default=True)
    enable_sam2_segmentation: bool = Field(default=True)
    sam2_model_id: str = Field(default="facebook/sam2.1-hiera-tiny")
    sam2_model_revision: str = Field(
        default="de431c4043854a71d8101e17995dfe596bf101a5"
    )
    sam2_max_dim: int = Field(default=1024, ge=256, le=2048)
    enable_sst_forecast: bool = Field(default=True)
    lstm_model_dir: Path = Field(default=Path("./models/v03/lstm"))
    lstm_artifact_dir: Path = Field(default=Path("./artifacts/v03/lstm"))
    enable_bleaching_risk_model: bool = Field(default=True)
    xgboost_model_dir: Path = Field(default=Path("./models/v03/xgboost"))
    xgboost_artifact_dir: Path = Field(default=Path("./artifacts/v03/xgboost"))
    enable_noaa_bleaching_risk: bool = Field(default=True)
    xgboost_noaa_model_dir: Path = Field(default=Path("./models/v03/xgboost_noaa_crw"))
    xgboost_noaa_artifact_dir: Path = Field(
        default=Path("./artifacts/v03/xgboost_noaa_crw")
    )
    noaa_erddap_timeout_seconds: int = Field(default=20, ge=5, le=120)
    noaa_erddap_cache_dir: Path = Field(default=Path("./artifacts/noaa_crw_cache"))
    enable_coral_detection: bool = Field(default=False)
    detector_weights_path: Path | None = Field(default=None)
    enable_species_taxonomy: bool = Field(default=True)
    taxonomy_weights_path: Path | None = Field(
        default=Path("./models/v03/taxonomy/efficientnetv2s_coral_morphology.safetensors")
    )
    enable_vit_xai: bool = Field(default=True)
    enable_copernicus: bool = Field(default=False)
    copernicusmarine_service_username: SecretStr | None = Field(default=None)
    copernicusmarine_service_password: SecretStr | None = Field(default=None)
    copernicus_cache_ttl_seconds: int = Field(default=21600, ge=60)
    copernicus_default_days: int = Field(default=30, ge=1, le=90)

    max_upload_mb: int = Field(default=10, ge=1, le=100)
    max_image_pixels: int = Field(default=16_000_000, ge=4096)
    upload_expiry_hours: int = Field(default=24, ge=1)

    climate_cache_ttl_seconds: int = Field(default=21600, ge=60)
    climate_delayed_days: int = Field(default=3, ge=1)

    cors_origins: str = Field(default="http://localhost:5173")
    serve_frontend: bool = Field(default=False)
    frontend_dist_dir: Path = Field(default=Path("./frontend/dist"))

    # Authentication, JWT session & RBAC settings (M4)
    jwt_secret: SecretStr | None = Field(default=None)
    jwt_expiry_minutes: int = Field(default=480, ge=5, le=43200)
    initial_admin_email: str | None = Field(default=None)
    initial_admin_password: SecretStr | None = Field(default=None)
    auth_rate_limit_max_attempts: int = Field(default=10, ge=1, le=500)
    auth_rate_limit_window_seconds: int = Field(default=60, ge=5, le=3600)

    @field_validator(
        "data_dir",
        "hf_home",
        "frontend_dist_dir",
        "lstm_model_dir",
        "lstm_artifact_dir",
        "xgboost_model_dir",
        "xgboost_artifact_dir",
        "xgboost_noaa_model_dir",
        "xgboost_noaa_artifact_dir",
        "noaa_erddap_cache_dir",
        mode="before",
    )
    @classmethod
    def _resolve_relative_dirs(cls, v: Any) -> Path:
        root = resolve_repo_root()
        return _resolve_repo_path(v, root)

    @field_validator("detector_weights_path", "taxonomy_weights_path", mode="before")
    @classmethod
    def _resolve_optional_paths(cls, v: Any) -> Path | None:
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            return None
        root = resolve_repo_root()
        return _resolve_repo_path(v, root)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if not raw:
            return []
        if raw.startswith("["):
            import json

            parsed = json.loads(raw)
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [item.strip() for item in raw.split(",") if item.strip()]

    def export_hf_env(self) -> None:
        """Export HF_HOME and HF_HUB_OFFLINE before importing transformers/huggingface_hub."""
        os.environ["HF_HOME"] = str(self.hf_home)
        if self.model_offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.export_hf_env()
    return settings


def reset_settings_cache() -> Settings:
    get_settings.cache_clear()
    return get_settings()
