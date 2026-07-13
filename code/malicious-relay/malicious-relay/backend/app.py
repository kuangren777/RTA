"""FastAPI application for malicious relay simulation platform."""
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import routes_simulate, routes_runs, routes_configs, routes_exports, routes_proxy

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.proxy_stats = {
        "requests_total": 0,
        "stream_requests": 0,
        "streamed_total": 0,
        "tampered_responses": 0,
        "tampered_total": 0,
        "upstream_errors": 0,
        "errors_total": 0,
        "last_error": None,
    }
    yield


app = FastAPI(
    title="Malicious Relay Simulation Platform",
    description="Local simulation platform for the research experiments",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_simulate.router, prefix="/api/simulate", tags=["simulate"])
app.include_router(routes_runs.router, prefix="/api/runs", tags=["runs"])
app.include_router(routes_configs.router, prefix="/api/configs", tags=["configs"])
app.include_router(routes_exports.router, prefix="/api/exports", tags=["exports"])
app.include_router(routes_proxy.router, tags=["proxy"])


def _strip_api_prefix(path: str) -> str:
    if path.startswith("/api/"):
        return path[4:]
    return path


for route in list(app.router.routes):
    if getattr(route, "path", "").startswith("/api/"):
        app.add_api_route(
            _strip_api_prefix(route.path),
            route.endpoint,
            methods=list(route.methods or []),
            tags=list(getattr(route, "tags", []) or []),
            include_in_schema=False,
            name=f"legacy_{getattr(route, 'name', 'route')}_{_strip_api_prefix(route.path)}",
        )

@app.get("/")
def root():
    return {"message": "Malicious Relay Simulation Platform API", "version": "1.0.0"}

@app.get("/health")
def health():
    return {"status": "ok"}
