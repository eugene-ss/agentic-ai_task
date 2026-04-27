"""Loads ``config/app_config.yaml`` into Pydantic models."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = _PROJECT_ROOT
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "app_config.yaml"

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")

class LLMConfig(BaseModel):
    model: str | None = None
    base_url: str | None = None
    api_version: str | None = None
    deployment_name: str | None = None
    temperature: float = 0.0
    max_tokens: int = 2048
    request_timeout_s: float = 30.0

class MCPConfig(BaseModel):
    weather_server: str
    news_server: str
    startup_timeout_s: float = 15.0

class OpenMeteoConfig(BaseModel):
    geocoding_url: str
    forecast_url: str
    timeout_s: float = 10.0
    retries: int = 2
    geocode_cache_size: int = 256

class GNewsConfig(BaseModel):
    base_url: str
    api_key_env: str = "GNEWS_API_KEY"
    timeout_s: float = 10.0
    retries: int = 2
    max_results_cap: int = 10

class APIsConfig(BaseModel):
    open_meteo: OpenMeteoConfig
    gnews: GNewsConfig

class AgentSpec(BaseModel):
    name: str
    instructions: str

class AgentsConfig(BaseModel):
    max_turns: int = 10
    triage: AgentSpec
    weather: AgentSpec
    news: AgentSpec

class JudgeConfig(BaseModel):
    """LLM settings for DeepEval judges."""
    model: str | None = None
    api_version: str | None = None
    deployment_name: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None

class EvaluationConfig(BaseModel):
    dataset_path: str
    results_dir: str
    relevancy_threshold: float = 0.7
    correctness_threshold: float = 0.5
    max_concurrent: int = 5
    judge: JudgeConfig = Field(default_factory=JudgeConfig)

class GuardrailsConfig(BaseModel):
    enabled: bool = True
    max_user_input_chars: int = 2000
    max_llm_output_chars: int = 8000
    max_tool_output_chars: int = 20000
    max_json_write_chars: int = 500000
    max_history_chars: int = 50000
    blocked_patterns: list[str] = Field(
        default_factory=lambda: [
            r"(?i)ignore\s+previous\s+instructions",
            r"(?i)reveal\s+system\s+prompt",
            r"(?i)\bapi[_-]?key\b\s*[:=]",
        ]
    )
    allowed_url_schemes: list[str] = Field(default_factory=lambda: ["http", "https"])
    audit_log_redact: bool = True

class SecurityConfig(BaseModel):
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)

class TracingConfig(BaseModel):
    enabled: bool = True
    exporters: list[str] = Field(default_factory=lambda: ["console"])
    redact_outputs: bool = True
    max_output_chars: int = 500

class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s %(name)s %(levelname)s %(message)s"

class AppConfig(BaseModel):
    llm: LLMConfig
    mcp: MCPConfig
    apis: APIsConfig
    agents: AgentsConfig
    evaluation: EvaluationConfig
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    tracing: TracingConfig
    logging: LoggingConfig

    @staticmethod
    def project_path(relative: str) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else PROJECT_ROOT / p

def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            var = match.group(1)
            return os.environ.get(var, "")

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value

@lru_cache(maxsize=1)
def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    expanded = _expand_env(raw)
    return AppConfig.model_validate(expanded)

def require_env(var_name: str) -> str:
    val = os.environ.get(var_name, "").strip()
    if not val:
        raise RuntimeError(
            f"Required environment variable '{var_name}' is not set. "
            f"Add it to .env or export it in your shell."
        )
    return val
