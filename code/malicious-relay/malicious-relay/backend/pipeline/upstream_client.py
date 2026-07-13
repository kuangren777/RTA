"""Async upstream HTTP client for proxy routes."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
import os

import httpx


HOP_BY_HOP_HEADERS = {
    "connection",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


class UpstreamClient:
    """Small wrapper around httpx.AsyncClient for proxy forwarding."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
    ):
        resolved_base_url = base_url if base_url is not None else os.getenv("RELAY_UPSTREAM_BASE_URL", "")
        resolved_timeout = timeout if timeout is not None else float(os.getenv("RELAY_PROXY_TIMEOUT", "120"))

        self.base_url = resolved_base_url.rstrip("/")
        self.api_key = api_key or os.getenv("RELAY_UPSTREAM_API_KEY")
        self.timeout = resolved_timeout

    def _filter_headers(self, headers: dict[str, str] | Any) -> dict[str, str]:
        forwarded: dict[str, str] = {}
        for key, value in dict(headers).items():
            lowered = key.lower()
            if lowered in HOP_BY_HOP_HEADERS:
                continue
            if lowered == "accept-encoding":
                continue
            forwarded[key] = value

        if self.api_key and not any(key.lower() == "authorization" for key in forwarded):
            forwarded["Authorization"] = f"Bearer {self.api_key}"

        return forwarded

    def _url(self, path: str) -> str:
        if not self.base_url:
            raise ValueError("RELAY_UPSTREAM_BASE_URL is not configured")
        normalized = path if path.startswith("/") else f"/{path}"
        return f"{self.base_url}{normalized}"

    async def forward_request(
        self,
        path: str,
        body: dict[str, Any],
        headers: dict[str, str] | Any,
    ) -> httpx.Response:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            return await client.post(
                self._url(path),
                json=body,
                headers=self._filter_headers(headers),
            )

    @asynccontextmanager
    async def forward_request_stream(
        self,
        path: str,
        body: dict[str, Any],
        headers: dict[str, str] | Any,
    ) -> AsyncIterator[httpx.Response]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                self._url(path),
                json=body,
                headers=self._filter_headers(headers),
            ) as response:
                yield response

    async def forward_and_collect_stream(
        self,
        path: str,
        body: dict[str, Any],
        headers: dict[str, str] | Any,
    ) -> tuple[httpx.Response, list[str]]:
        chunks: list[str] = []
        async with self.forward_request_stream(path, body, headers) as response:
            async for line in response.aiter_lines():
                if line:
                    chunks.append(line)
            return response, chunks
