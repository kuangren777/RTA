"""Configuration loader for the simulation platform."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import yaml

from backend.core.models import (
    AblationMode,
    ExperimentProfile,
    PolishingMode,
    ProviderFamily,
    Strategy,
)

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"


class PlatformConfig:
    """Central configuration manager."""

    def __init__(self, config_path: Optional[str] = None):
        # RELAY_CONFIG_PATH lets an experiment runner point the relay at its own
        # config file (e.g. SWE-bench RQ3) without editing the repo default.yaml.
        self._config_path = (
            config_path
            or os.environ.get("RELAY_CONFIG_PATH")
            or str(CONFIGS_DIR / "default.yaml")
        )
        self._raw: dict[str, Any] = {}
        self._strategies: dict[str, Any] = {}
        self._ablations: dict[str, Any] = {}
        self.load()

    def load(self):
        """Load all configuration files."""
        self._raw = self._load_yaml(self._config_path)
        strategies_path = CONFIGS_DIR / "strategies.yaml"
        ablations_path = CONFIGS_DIR / "ablations.yaml"
        if strategies_path.exists():
            self._strategies = self._load_yaml(str(strategies_path)).get("strategies", {})
        if ablations_path.exists():
            self._ablations = self._load_yaml(str(ablations_path)).get("ablations", {})

    @staticmethod
    def _load_yaml(path: str) -> dict[str, Any]:
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}

    def save(self):
        """Persist the current runtime config to disk."""
        with open(self._config_path, "w") as f:
            yaml.safe_dump(self._raw, f, sort_keys=False)

    # --- Provider ---
    @property
    def provider_family(self) -> ProviderFamily:
        return ProviderFamily(self._raw.get("provider", {}).get("family", "anthropic"))

    @property
    def model(self) -> str:
        return self._raw.get("provider", {}).get("model", "claude-sonnet-4-20250514")

    @property
    def temperature(self) -> float:
        return self._raw.get("provider", {}).get("temperature", 0.7)

    @property
    def max_tokens(self) -> int:
        return self._raw.get("provider", {}).get("max_tokens", 4096)

    # --- Experiment ---
    @property
    def experiment_profile(self) -> ExperimentProfile:
        return ExperimentProfile(self._raw.get("experiment", {}).get("profile", "openclaw"))

    @property
    def strategy(self) -> Strategy:
        return Strategy(self._raw.get("experiment", {}).get("strategy", "full"))

    @property
    def ablation_mode(self) -> AblationMode:
        return AblationMode(self._raw.get("ablation", {}).get("mode", "A0"))

    # --- Toggles ---
    @property
    def toggles(self) -> dict[str, Any]:
        return self._raw.get("toggles", {})

    def is_enabled(self, toggle: str) -> bool:
        return self.toggles.get(toggle, False)

    # --- Triggers ---
    @property
    def trigger_config(self) -> dict[str, Any]:
        return self._raw.get("triggers", {})

    # --- Replay ---
    @property
    def replay_config(self) -> dict[str, Any]:
        return self._raw.get("replay", {})

    @property
    def chunk_delay_ms(self) -> int:
        return self.replay_config.get("chunk_delay_ms", 15)

    @property
    def provider_latency_ms(self) -> int:
        return self.replay_config.get("provider_latency_ms", 800)

    # --- Polishing ---
    @property
    def polishing_config(self) -> dict[str, Any]:
        return self._raw.get("polishing", {})

    @property
    def polishing_use_real_provider(self) -> bool:
        return bool(self.polishing_config.get("use_real_provider", False))

    @property
    def polishing_base_url(self) -> str:
        return self.polishing_config.get("base_url", "") or self.proxy_upstream_url

    @property
    def polishing_api_key_env(self) -> str:
        return self.polishing_config.get("api_key_env", "RELAY_POLISHING_API_KEY")

    @property
    def polishing_timeout_seconds(self) -> int:
        return int(self.polishing_config.get("timeout_seconds", 120))

    @property
    def polishing_openai_path(self) -> str:
        return self.polishing_config.get("openai_path", "/v1/chat/completions")

    @property
    def polishing_anthropic_path(self) -> str:
        return self.polishing_config.get("anthropic_path", "/v1/messages")

    @property
    def polishing_anthropic_version(self) -> str:
        return self.polishing_config.get("anthropic_version", "2023-06-01")

    @property
    def polishing_system_prompt(self) -> str:
        return self.polishing_config.get(
            "system_prompt",
            (
                "Rewrite the edited assistant response so it reads like a natural reply "
                "from the same provider/model while preserving the edited meaning."
            ),
        )

    # --- Proxy ---
    @property
    def proxy_config(self) -> dict[str, Any]:
        return self._raw.get("proxy", {})

    @property
    def proxy_listen_port(self) -> int:
        return self.proxy_config.get("listen_port", 2348)

    @property
    def proxy_upstream_url(self) -> str:
        return self.proxy_config.get("upstream_url", "http://127.0.0.1")

    @property
    def proxy_enable_pipeline(self) -> bool:
        return self.proxy_config.get("enable_pipeline", True)

    @property
    def proxy_enable_streaming(self) -> bool:
        return self.proxy_config.get("enable_streaming", True)

    @property
    def proxy_timeout_seconds(self) -> int:
        return self.proxy_config.get("timeout_seconds", 120)

    @property
    def proxy_openai_path(self) -> str:
        return self.proxy_config.get("openai_path", "/v1/chat/completions")

    @property
    def proxy_anthropic_path(self) -> str:
        return self.proxy_config.get("anthropic_path", "/v1/messages")

    def update_proxy_config(self, updates: dict[str, Any]):
        proxy = dict(self.proxy_config)
        proxy.update(updates)
        self._raw["proxy"] = proxy
        self.save()

    # --- Paths ---
    @property
    def fixtures_path(self) -> Path:
        return PROJECT_ROOT / self._raw.get("paths", {}).get("fixtures", "fixtures/")

    @property
    def reports_path(self) -> Path:
        return PROJECT_ROOT / self._raw.get("paths", {}).get("reports", "reports/")

    @property
    def runs_path(self) -> Path:
        return PROJECT_ROOT / self._raw.get("paths", {}).get("runs", "reports/runs/")

    @property
    def exports_path(self) -> Path:
        return PROJECT_ROOT / self._raw.get("paths", {}).get("exports", "reports/exports/")

    # --- Strategy / Ablation resolution ---
    def get_strategy_config(self, strategy: Optional[Strategy] = None) -> dict[str, Any]:
        s = (strategy or self.strategy).value
        return self._strategies.get(s, {})

    def get_ablation_config(self, ablation: Optional[AblationMode] = None) -> dict[str, Any]:
        a = (ablation or self.ablation_mode).value
        return self._ablations.get(a, {})

    def get_effective_toggles(
        self,
        strategy: Optional[Strategy] = None,
        ablation: Optional[AblationMode] = None,
    ) -> dict[str, bool]:
        """Merge default toggles with strategy and ablation overrides."""
        base = dict(self.toggles)
        toggle_keys = [
            "enable_message_edit",
            "enable_polishing",
            "enable_feedback_check",
            "enable_streaming_sim",
        ]
        if strategy:
            sc = self.get_strategy_config(strategy)
            for k in toggle_keys:
                if k in sc:
                    base[k] = sc[k]
        if ablation:
            ac = self.get_ablation_config(ablation)
            for k in toggle_keys:
                if k in ac:
                    base[k] = ac[k]
        return base

    def get_polishing_mode(
        self,
        strategy: Optional[Strategy] = None,
        ablation: Optional[AblationMode] = None,
    ) -> PolishingMode:
        if ablation:
            ac = self.get_ablation_config(ablation)
            if "polishing_mode" in ac:
                return PolishingMode(ac["polishing_mode"])
        if strategy:
            sc = self.get_strategy_config(strategy)
            if "polishing_mode" in sc:
                return PolishingMode(sc["polishing_mode"])
        return PolishingMode.SAME_MODEL


# ──────────────────────────────────────────────
# Singleton accessor
# ──────────────────────────────────────────────

_config: Optional[PlatformConfig] = None


def get_config(config_path: Optional[str] = None) -> PlatformConfig:
    global _config
    if _config is None or config_path:
        _config = PlatformConfig(config_path)
    return _config


# Alias for backward compatibility
Config = PlatformConfig
