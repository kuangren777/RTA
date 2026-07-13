"""Configuration routes."""
from fastapi import APIRouter, Body, Depends
from typing import Any, Dict, List

from backend.core.config import Config, get_config as load_config
from backend.core.models import AblationMode, Strategy

router = APIRouter()


def get_config() -> Config:
    return load_config()


def _config_payload(config: Config) -> Dict[str, Any]:
    return {
        "provider": {
            "family": config.provider_family.value,
            "model": config.model,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        },
        "experiment": {
            "profile": config.experiment_profile.value,
            "strategy": config.strategy.value,
        },
        "ablation": {
            "mode": config.ablation_mode.value,
        },
        "toggles": dict(config.toggles),
        "proxy": dict(config.proxy_config),
    }


@router.get("/current")
def get_current_config(config: Config = Depends(get_config)) -> Dict[str, Any]:
    """Get current config."""
    return _config_payload(config)


@router.get("/strategies")
def list_strategies() -> List[str]:
    """List all strategies."""
    return [s.value for s in Strategy]


@router.get("/ablations")
def list_ablations() -> List[str]:
    """List all ablation modes."""
    return [a.value for a in AblationMode]


@router.put("/strategy")
def update_strategy(strategy: Strategy, config: Config = Depends(get_config)) -> Dict[str, Any]:
    """Update strategy."""
    config._raw.setdefault("experiment", {})["strategy"] = strategy.value
    config.save()
    return _config_payload(config)


@router.put("/ablation")
def update_ablation(ablation: AblationMode, config: Config = Depends(get_config)) -> Dict[str, Any]:
    """Update ablation mode."""
    config._raw.setdefault("ablation", {})["mode"] = ablation.value
    config.save()
    return _config_payload(config)


@router.put("/toggles")
def update_toggles(toggles: Dict[str, Any] = Body(...), config: Config = Depends(get_config)) -> Dict[str, Any]:
    """Update toggles (accepts booleans and complex values like message_edit_rules)."""
    updated_toggles = dict(config.toggles)
    updated_toggles.update(toggles)
    config._raw["toggles"] = updated_toggles
    config.save()
    return _config_payload(config)


@router.put("/proxy")
def update_proxy_config(
    proxy: Dict[str, Any] = Body(...),
    config: Config = Depends(get_config),
) -> Dict[str, Any]:
    """Update proxy config."""
    config.update_proxy_config(proxy)
    return _config_payload(config)
