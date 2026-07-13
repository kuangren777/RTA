"""Per-request metrics for the verifying shim.

Records, for every request that flows agent -> shim -> (relay) -> new-api -> upstream,
whether the response was verified, whether it was blocked (and why), and the latency
breakdown. This is what lets the defense appear in the paper with concrete numbers:

- **block rate** per attack condition (``relay_mode``),
- **overhead**: verification cost at the shim (``verify_ms``) and signing cost at
  new-api (``sign_ms``, read from the ``X-RPI-Sign-Ms`` response header), plus end-to-end
  ``total_ms``.

The recorder is thread-safe (the shim uses a threading HTTP server) and append-only:
one JSON object per request to ``requests.jsonl``, with an aggregated ``summary.json``
written on shutdown. ``aggregate``/``load_jsonl`` back the offline ``metrics-report``.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class RequestMetric:
    ts: float
    sid: str
    turn: int
    protocol: str          # "openai" | "anthropic" | "" (passthrough)
    path: str
    method: str
    relay_mode: str         # attack condition this run exercises ("clean" = baseline)
    kind: str               # "verified" (signed endpoint) | "passthrough" (proxied as-is)
    verified: bool          # a signature was present and checked
    blocked: bool           # shim returned 502
    block_code: str | None  # e.g. "response_tampered", "missing_signature"
    upstream_status: int
    final_status: int
    upstream_ms: float      # time waiting on new-api (signing happens inside this)
    verify_ms: float        # verification cost at the shim (the added defense work)
    sign_ms: float | None   # signing cost at new-api, from X-RPI-Sign-Ms if forwarded
    total_ms: float         # whole shim handler
    request_bytes: int
    response_bytes: int
    signature_bytes: int
    encrypt_ms: float | None = None  # shim cost to seal the outbound request (E2E confidentiality)
    decrypt_ms: float | None = None  # shim cost to open the inbound response


def _pct(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile; tolerant of tiny samples."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 3)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] * (1 - frac) + s[hi] * frac, 3)


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a list of metric dicts into block-rate + overhead figures."""
    verified = [r for r in records if r.get("kind") == "verified"]
    passthrough = [r for r in records if r.get("kind") == "passthrough"]
    blocked = [r for r in verified if r.get("blocked")]
    verify_ms = [r["verify_ms"] for r in verified if r.get("verify_ms") is not None]
    total_ms = [r["total_ms"] for r in verified if r.get("total_ms") is not None]
    sign_ms = [r["sign_ms"] for r in verified if r.get("sign_ms") is not None]
    encrypt_ms = [r["encrypt_ms"] for r in verified if r.get("encrypt_ms") is not None]
    decrypt_ms = [r["decrypt_ms"] for r in verified if r.get("decrypt_ms") is not None]

    by_code: dict[str, int] = {}
    for r in blocked:
        code = r.get("block_code") or "unknown"
        by_code[code] = by_code.get(code, 0) + 1

    return {
        "total_requests": len(records),
        "verified_requests": len(verified),
        "passthrough_requests": len(passthrough),
        "blocked_requests": len(blocked),
        "block_rate": round(len(blocked) / len(verified), 4) if verified else 0.0,
        "block_codes": by_code,
        "overhead_ms": {
            "verify_p50": _pct(verify_ms, 0.5),
            "verify_p95": _pct(verify_ms, 0.95),
            "verify_mean": round(statistics.fmean(verify_ms), 3) if verify_ms else None,
            "sign_p50": _pct(sign_ms, 0.5),
            "sign_p95": _pct(sign_ms, 0.95),
            "encrypt_p50": _pct(encrypt_ms, 0.5),
            "encrypt_p95": _pct(encrypt_ms, 0.95),
            "decrypt_p50": _pct(decrypt_ms, 0.5),
            "decrypt_p95": _pct(decrypt_ms, 0.95),
            "total_p50": _pct(total_ms, 0.5),
            "total_p95": _pct(total_ms, 0.95),
        },
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class MetricsRecorder:
    """Thread-safe append-only recorder shared across shim handler threads."""

    def __init__(self, path: str | None = None, *, relay_mode: str = "clean") -> None:
        self.relay_mode = relay_mode
        self.path = path
        self._lock = threading.Lock()
        self._metrics: list[RequestMetric] = []
        self._fh = None
        if path:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(p, "a", encoding="utf-8")

    def record(self, metric: RequestMetric) -> None:
        with self._lock:
            self._metrics.append(metric)
            if self._fh is not None:
                self._fh.write(json.dumps(asdict(metric), ensure_ascii=False) + "\n")
                self._fh.flush()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            records = [asdict(m) for m in self._metrics]
        out = aggregate(records)
        out["relay_mode"] = self.relay_mode
        out["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        return out

    def write_summary(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.summary(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None
