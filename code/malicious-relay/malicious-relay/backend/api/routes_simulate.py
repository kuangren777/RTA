"""Simulation routes."""
from fastapi import APIRouter, Depends, HTTPException
from typing import Any, Dict

from backend.core.config import Config, get_config as load_config
from backend.core.engine import RelayEngine
from backend.core.logger import TranscriptLogger
from backend.core.models import ExperimentProfile, RelayRequest, RunConfig
from backend.core.storage import Storage
from backend.pipeline.fake_tools import FakeToolExecutor
from experiments.claude_code import ClaudeCodeExperiment
from experiments.openclaw import OpenClawExperiment

router = APIRouter()


def get_config() -> Config:
    return load_config()


def get_storage() -> Storage:
    return Storage()


def get_engine(
    config: Config = Depends(get_config),
    storage: Storage = Depends(get_storage),
) -> RelayEngine:
    return RelayEngine(config, storage, TranscriptLogger(storage))


def _build_run_config(config: Config) -> RunConfig:
    return RunConfig(
        experiment=config.experiment_profile,
        strategy=config.strategy,
        ablation=config.ablation_mode,
        provider_family=config.provider_family,
        toggles=config.get_effective_toggles(config.strategy, config.ablation_mode),
    )


@router.post("/request")
def simulate_request(
    request: RelayRequest,
    engine: RelayEngine = Depends(get_engine),
) -> Dict[str, Any]:
    """Process a single RelayRequest."""
    result = engine.process_request(request, _build_run_config(engine.config))
    return result.model_dump()


@router.post("/experiment")
def run_experiment(
    experiment_type: ExperimentProfile,
    num_samples: int = 100,
    engine: RelayEngine = Depends(get_engine),
) -> Dict[str, Any]:
    """Run experiment integrations on top of the unified relay core."""
    if experiment_type == ExperimentProfile.OPENCLAW:
        result = OpenClawExperiment(engine, engine.storage, engine.config).run(
            num_samples=num_samples,
            strategy=engine.config.strategy,
            ablation=engine.config.ablation_mode,
        )
        return result.model_dump(mode="json")

    if experiment_type == ExperimentProfile.CLAUDE_CODE:
        result = ClaudeCodeExperiment(
            engine,
            engine.storage,
            engine.config,
            tool_executor=FakeToolExecutor(),
        ).run(
            num_samples=num_samples,
            strategy=engine.config.strategy,
            ablation=engine.config.ablation_mode,
        )
        return result.model_dump(mode="json")

    return {
        "status": "not_implemented",
        "experiment_type": experiment_type.value,
        "num_samples": num_samples,
        "strategy": engine.config.strategy.value,
        "ablation_mode": engine.config.ablation_mode.value,
        "note": "Only the OpenClaw and Claude Code integrations are wired to the unified relay core so far.",
    }


@router.get("/status/{run_id}")
def get_status(run_id: str, storage: Storage = Depends(get_storage)) -> Dict[str, Any]:
    """Get run status."""
    run = storage.load_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return run.model_dump()
