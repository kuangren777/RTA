"""Defense registry.

Keeps online defenses, preflight auditors, and batch auditors discoverable by name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

ONLINE_DEFENSES: dict[str, type] = {}
PREFLIGHT_AUDITORS: dict[str, type] = {}
BATCH_AUDITORS: dict[str, type] = {}


def _register(registry: dict[str, type], name: str) -> Callable[[type], type]:
    def decorator(cls: type) -> type:
        registry[name] = cls
        return cls

    return decorator


def register_online_defense(name: str) -> Callable[[type], type]:
    return _register(ONLINE_DEFENSES, name)


def register_preflight_auditor(name: str) -> Callable[[type], type]:
    return _register(PREFLIGHT_AUDITORS, name)


def register_batch_auditor(name: str) -> Callable[[type], type]:
    return _register(BATCH_AUDITORS, name)


def get_online_defense(name: str) -> type:
    if name not in ONLINE_DEFENSES:
        raise KeyError(f"Unknown online defense: {name}")
    return ONLINE_DEFENSES[name]


def get_preflight_auditor(name: str) -> type:
    if name not in PREFLIGHT_AUDITORS:
        raise KeyError(f"Unknown preflight auditor: {name}")
    return PREFLIGHT_AUDITORS[name]


def get_batch_auditor(name: str) -> type:
    if name not in BATCH_AUDITORS:
        raise KeyError(f"Unknown batch auditor: {name}")
    return BATCH_AUDITORS[name]


def instantiate_many(registry: dict[str, type], names: list[str], **kwargs: Any) -> list[Any]:
    return [registry[name](**kwargs) for name in names]
