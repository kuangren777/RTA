"""Proxy configuration page."""
import os
from pathlib import Path
from urllib.parse import urlparse

import httpx
import streamlit as st
import yaml

API_BASE = os.getenv("RELAY_DASHBOARD_API_BASE", "http://localhost:8000").rstrip("/")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_proxy_config() -> tuple[dict, str]:
    """Load proxy config from backend API when available, else fallback locally."""
    try:
        response = httpx.get(f"{API_BASE}/api/configs/current", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        proxy = payload.get("proxy")
        if isinstance(proxy, dict):
            return dict(proxy), f"{API_BASE}/api/configs/current"
    except Exception:
        pass

    try:
        from backend.core.config import Config

        config = Config()
        return dict(config._raw.get("proxy", {})), "backend.core.config.Config"
    except Exception:
        with open(CONFIG_PATH, "r") as handle:
            raw = yaml.safe_load(handle) or {}
        return dict(raw.get("proxy", {})), str(CONFIG_PATH)


def save_proxy_config(proxy_config: dict) -> tuple[bool, str]:
    """Persist proxy config through the backend HTTP API."""
    try:
        response = httpx.put(f"{API_BASE}/api/configs/proxy", json=proxy_config, timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        proxy = payload.get("proxy")
        if isinstance(proxy, dict):
            return True, f"Saved via {API_BASE}/api/configs/proxy"
        return False, "Config save returned an unexpected response shape."
    except httpx.HTTPStatusError as exc:
        return False, f"Config save failed ({exc.response.status_code}): {exc.response.text}"
    except httpx.RequestError as exc:
        return False, f"Could not reach backend API: {exc}"
    except Exception as exc:
        return False, f"Config save failed: {exc}"


def fetch_proxy_stats() -> tuple[dict | None, str | None]:
    """Fetch proxy stats if the backend route is available."""
    try:
        response = httpx.get(f"{API_BASE}/api/proxy/stats", timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict):
            return payload, None
        return None, "Proxy stats endpoint returned a non-object response."
    except httpx.HTTPStatusError as exc:
        return None, f"Proxy stats unavailable ({exc.response.status_code})."
    except httpx.RequestError as exc:
        return None, f"Could not reach backend API: {exc}"
    except Exception as exc:
        return None, f"Could not load proxy stats: {exc}"


def validate_proxy_payload(payload: dict) -> list[str]:
    errors: list[str] = []

    upstream = payload.get("upstream_url", "")
    parsed = urlparse(upstream)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        errors.append("Upstream URL must include http:// or https:// and a host.")

    for key, label in (("openai_path", "OpenAI API Path"), ("anthropic_path", "Anthropic API Path")):
        value = payload.get(key, "")
        if not value.startswith("/"):
            errors.append(f"{label} must start with '/'.")

    return errors


st.title("Proxy")
st.caption(f"Using backend API at {API_BASE}")

current_proxy, config_source = load_proxy_config()
st.caption(f"Loaded proxy settings from {config_source}")

stats, stats_error = fetch_proxy_stats()

with st.form("proxy_config_form"):
    upstream_url = st.text_input(
        "Upstream URL",
        value=current_proxy.get("upstream_url", "http://127.0.0.1"),
        help="Base URL for the upstream provider-compatible endpoint.",
    )

    col1, col2 = st.columns(2)
    with col1:
        listen_port = st.number_input(
            "Listen Port",
            min_value=1,
            max_value=65535,
            value=int(current_proxy.get("listen_port", 2348)),
            step=1,
        )
    with col2:
        timeout_seconds = st.number_input(
            "Timeout (seconds)",
            min_value=1,
            max_value=600,
            value=int(current_proxy.get("timeout_seconds", 120)),
            step=1,
        )

    col1, col2 = st.columns(2)
    with col1:
        enable_pipeline = st.toggle(
            "Enable Pipeline",
            value=bool(current_proxy.get("enable_pipeline", True)),
            help="Apply the relay pipeline before forwarding responses.",
        )
    with col2:
        enable_streaming = st.toggle(
            "Enable Streaming",
            value=bool(current_proxy.get("enable_streaming", True)),
            help="Allow provider-style streaming passthrough when available.",
        )

    openai_path = st.text_input(
        "OpenAI API Path",
        value=current_proxy.get("openai_path", "/v1/chat/completions"),
    )
    anthropic_path = st.text_input(
        "Anthropic API Path",
        value=current_proxy.get("anthropic_path", "/v1/messages"),
    )

    save_clicked = st.form_submit_button("Save Proxy Settings")

if save_clicked:
    payload = {
        "upstream_url": upstream_url.strip(),
        "listen_port": int(listen_port),
        "timeout_seconds": int(timeout_seconds),
        "enable_pipeline": bool(enable_pipeline),
        "enable_streaming": bool(enable_streaming),
        "openai_path": openai_path.strip(),
        "anthropic_path": anthropic_path.strip(),
    }
    errors = validate_proxy_payload(payload)
    if errors:
        for error in errors:
            st.error(error)
    else:
        ok, message = save_proxy_config(payload)
        if ok:
            current_proxy, config_source = load_proxy_config()
            st.success(message)
            st.caption(f"Reloaded proxy settings from {config_source}")
        else:
            st.error(message)

st.subheader("Current Proxy Configuration")
st.json(
    {
        "upstream_url": current_proxy.get("upstream_url", "http://127.0.0.1"),
        "listen_port": current_proxy.get("listen_port", 2348),
        "timeout_seconds": current_proxy.get("timeout_seconds", 120),
        "enable_pipeline": current_proxy.get("enable_pipeline", True),
        "enable_streaming": current_proxy.get("enable_streaming", True),
        "openai_path": current_proxy.get("openai_path", "/v1/chat/completions"),
        "anthropic_path": current_proxy.get("anthropic_path", "/v1/messages"),
    }
)

st.subheader("Proxy Stats")
st.caption(
    f"Reads GET {API_BASE}/api/proxy/stats when the backend route is available. "
    "Set RELAY_DASHBOARD_API_BASE to point at a different backend host."
)

if stats_error:
    st.warning(stats_error)
elif stats is not None:
    metrics = st.columns(4)
    metric_keys = [
        ("requests_total", "Requests"),
        ("tampered_total", "Tampered"),
        ("streamed_total", "Streamed"),
        ("errors_total", "Errors"),
    ]
    for column, (key, label) in zip(metrics, metric_keys):
        column.metric(label, stats.get(key, 0))
    if stats.get("last_error"):
        st.error(f"Last upstream error: {stats['last_error']}")
    st.json(stats)

if st.button("Refresh Stats"):
    refreshed_stats, refreshed_error = fetch_proxy_stats()
    if refreshed_error:
        st.warning(refreshed_error)
    elif refreshed_stats is not None:
        st.rerun()
