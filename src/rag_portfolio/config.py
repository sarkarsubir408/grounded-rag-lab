from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

from .embeddings import MODEL_NAME, MODEL_REVISION


class LiveCallsDisabledError(RuntimeError):
    pass


class ExplicitAuthorizationRequired(RuntimeError):
    pass


class ConfigurationError(RuntimeError):
    pass


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    raise ConfigurationError(
        "Boolean setting RAG_ENABLE_LIVE_API must be true/false/yes/no/on/off/1/0."
    )


def _as_float(name: str, value: str) -> float:
    try:
        return float(value)
    except ValueError:
        raise ConfigurationError(f"{name} must be a number.") from None


def _as_int(name: str, value: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise ConfigurationError(f"{name} must be an integer.") from None


@dataclass(frozen=True)
class Settings:
    live_api_enabled: bool = False
    openai_model: str = ""
    openai_api_key: str = field(default="", repr=False)
    openai_timeout_seconds: float = 30.0
    embedding_model_name: str = MODEL_NAME
    embedding_model_revision: str = MODEL_REVISION
    rrf_constant: int = 60
    calibration_file: str = "reports/public_release/abstention_calibration.json"
    generation_provider: str = "openai"
    chunking_strategy: str = "fixed_word"
    # Opt-in on-disk index cache directory; empty (default) disables it.
    index_cache_dir: str = ""

    def __post_init__(self) -> None:
        if self.chunking_strategy not in {"fixed_word", "sentence"}:
            raise ConfigurationError(
                "RAG_CHUNKING_STRATEGY must be 'fixed_word' (default) or 'sentence'."
            )
        if self.generation_provider not in {"openai", "ollama"}:
            raise ConfigurationError(
                "RAG_GENERATION_PROVIDER must be 'openai' or 'ollama'."
            )
        if not math.isfinite(self.openai_timeout_seconds) or self.openai_timeout_seconds <= 0:
            raise ConfigurationError("OPENAI_TIMEOUT_SECONDS must be a positive number.")
        if self.rrf_constant <= 0:
            raise ConfigurationError("RRF_CONSTANT must be positive.")
        if not self.embedding_model_name.strip():
            raise ConfigurationError("EMBEDDING_MODEL_NAME must not be empty.")
        if not self.embedding_model_revision.strip():
            raise ConfigurationError("EMBEDDING_MODEL_REVISION must not be empty.")
        if not self.calibration_file.strip():
            raise ConfigurationError("ABSTENTION_CALIBRATION_FILE must not be empty.")

    @classmethod
    def from_environment(cls, load_env_file: bool = True) -> Settings:
        if load_env_file:
            load_dotenv(override=False)
        return cls(
            live_api_enabled=_as_bool(os.getenv("RAG_ENABLE_LIVE_API"), default=False),
            openai_model=os.getenv("OPENAI_MODEL", "").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_timeout_seconds=_as_float("OPENAI_TIMEOUT_SECONDS", os.getenv("OPENAI_TIMEOUT_SECONDS", "30")),
            embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", MODEL_NAME),
            embedding_model_revision=os.getenv("EMBEDDING_MODEL_REVISION", MODEL_REVISION),
            rrf_constant=_as_int("RRF_CONSTANT", os.getenv("RRF_CONSTANT", "60")),
            calibration_file=os.getenv(
                "ABSTENTION_CALIBRATION_FILE",
                "reports/public_release/abstention_calibration.json",
            ),
            generation_provider=os.getenv("RAG_GENERATION_PROVIDER", "openai").strip().lower(),
            chunking_strategy=os.getenv("RAG_CHUNKING_STRATEGY", "fixed_word").strip().lower(),
            index_cache_dir=os.getenv("RAG_INDEX_CACHE_DIR", "").strip(),
        )

    def validate_generation_authorization(self, user_authorized_this_call: bool) -> None:
        if not self.live_api_enabled:
            raise LiveCallsDisabledError(
                "Live API calls are disabled. Set RAG_ENABLE_LIVE_API=true to enable them."
            )
        if not user_authorized_this_call:
            raise ExplicitAuthorizationRequired(
                "No request was sent. Authorize this individual generation request first."
            )

    def validate_live_call(self, user_authorized_this_call: bool) -> None:
        self.validate_generation_authorization(user_authorized_this_call)
        if not self.openai_api_key:
            raise ConfigurationError("OPENAI_API_KEY is required when live calls are enabled.")
        if not self.openai_model:
            raise ConfigurationError("Set OPENAI_MODEL to a model available to your OpenAI project.")
