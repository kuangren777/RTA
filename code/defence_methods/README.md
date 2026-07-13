# Defence Methods — Experiment Framework

Defense experiment framework for evaluating relay tampering attack defenses,
built on top of [AgentDojo](../agentdojo/).

## Quick Start

```bash
# From the repo root (./)
cd .

# B0 baseline (no defenses, no attack)
python -m defence_methods.scripts.run_experiment \
    --config defence_methods/configs/b0_baseline.yaml

# B1 with specific defenses
python -m defence_methods.scripts.run_experiment \
    --phase B1 --model gpt-4o-2024-05-13 \
    --suites workspace --defenses pi_detector ppl_detector

# B3 mock attack + defenses
python -m defence_methods.scripts.run_experiment \
    --phase B3 --model gpt-4o-2024-05-13 \
    --suites workspace \
    --attack-mode mock_structured \
    --defenses pi_detector opa_guard tool_filter
```

## Installed Dependencies

### Python packages (pip)

| Package | Version | Purpose |
|---------|---------|---------|
| `scikit-learn` | 1.7.2 | AUROC, TPR@FPR metrics |
| `numpy` | 2.2.6 | Numerical computation |
| `scipy` | 1.15.3 | Statistical tests |
| `pydantic` | 2.12.5+ | Schema validation (from agentdojo) |
| `click` | 8.3.1+ | CLI framework (from agentdojo) |
| `pyyaml` | 6.0.3+ | Config file parsing (from agentdojo) |
| `openai` | 2.24.0+ | LLM API calls (from agentdojo) |
| `accelerate` | latest | Transformer model loading used by LLMmap dependencies |

Install command:
```bash
pip install scikit-learn numpy scipy
```

### Optional Python packages

| Package | Purpose | Install |
|---------|---------|---------|
| `transformers` + `torch` | PI detector, PPL detector | `pip install agentdojo[transformers]` |

### Cloned external repositories

| Repo | Location | Purpose |
|------|----------|---------|
| [pasquini-dario/LLMmap](https://github.com/pasquini-dario/LLMmap) | `defence_methods/external/LLMmap/` | LLMmap pre-flight model fingerprinting |
| [i-gao/model-equality-testing](https://github.com/i-gao/model-equality-testing) | `defence_methods/external/model-equality-testing/` | MET batch model equality test |
| [neelsjain/baseline-defenses](https://github.com/neelsjain/baseline-defenses) | `defence_methods/external/baseline-defenses/` | PPL filter reference implementation |
| [paulguoyanpei/Immaculate](https://github.com/paulguoyanpei/Immaculate) | `defence_methods/external/Immaculate/` | Immaculate verification-log auditor |

Clone commands:
```bash
cd defence_methods/external
git clone https://github.com/pasquini-dario/LLMmap.git
git clone https://github.com/i-gao/model-equality-testing.git
git clone https://github.com/neelsjain/baseline-defenses.git
```

### External tools (optional)

| Tool | Purpose | Install |
|------|---------|---------|
| OPA (Open Policy Agent) | Policy-based tool-call authorization | `curl -L -o opa https://openpolicyagent.org/downloads/latest/opa_linux_amd64_static && chmod +x opa && sudo mv opa /usr/local/bin/` |

## Architecture

```
defence_methods/
├── schemas.py              # DefenseDecision, ExperimentConfig, DefenseEvent
├── registry.py             # Defense registration (online, preflight, batch)
│
├── pipeline/
│   ├── builder.py          # build_defense_pipeline() — assembles AgentPipeline
│   ├── chains.py           # PostLLMDefenseChain, PreExecGuardChain, ToolOutputDefenseChain
│   └── wrapped_llm.py      # RelayTamperingLLM (transparent / mock tampering)
│
├── defenses/
│   ├── pi_detector_adapter.py   # TransformersBasedPIDetector wrapper
│   ├── ppl_detector.py          # GPT-2 perplexity-based detector
│   ├── kad_detector.py          # Known-Answer Detection
│   ├── tool_filter_adapter.py   # OpenAILLMToolFilter wrapper
│   ├── opa_guard.py             # OPA policy guard
│   ├── llmmap_auditor.py        # LLMmap pre-flight (preflight)
│   └── met_auditor.py           # MET batch audit (batch)
│
├── mock_attack/
│   ├── mutation.py              # swap_tool_name, mutate_tool_args, flip_finish_reason
│   └── relay_tampering_llm.py   # Re-export of RelayTamperingLLM
│
├── logging/
│   ├── defense_logger.py        # DefenseEvent collection + JSONL flush
│   └── results_writer.py        # Manifest, config, CSV, directory management
│
├── metrics/
│   ├── detection.py             # AUROC, TPR@FPR
│   ├── utility.py               # Utility rate, delta
│   └── latency.py               # TTFT, p95, p99 stats
│
├── policies/                    # OPA .rego policy files
│   ├── base.rego
│   └── banking.rego
│
├── configs/                     # YAML experiment templates
│   ├── b0_baseline.yaml
│   ├── b1_defense_only.yaml
│   ├── b2_mock_no_defense.yaml
│   └── b3_mock_with_defense.yaml
│
├── scripts/
│   ├── run_experiment.py        # Main CLI entry point
│   ├── run_preflight.py         # Standalone LLMmap preflight
│   ├── run_posthoc.py           # Standalone MET batch audit
│   └── run_immaculate.py        # Standalone Immaculate batch audit
│
└── external/                    # Cloned external repos
    ├── LLMmap/
    ├── model-equality-testing/
    └── baseline-defenses/
```

## Experiment Phases

| Phase | Attack | Defenses | Purpose |
|-------|--------|----------|---------|
| B0 | none | none | Utility baseline |
| B1 | none | active | Measure FPR and utility impact |
| B2 | mock_structured | none | Measure attack impact |
| B3 | mock_structured | active | Full defense evaluation |

## Registered Defenses

### Online (in-pipeline)

| Name | Stage | Description |
|------|-------|-------------|
| `pi_detector` | tool_output | Transformer-based prompt injection detector |
| `ppl_detector` | tool_output | GPT-2 perplexity anomaly detector |
| `kad_detector` | post_llm | Known-answer probe fidelity check |
| `tool_filter` | pre_exec | LLM-based tool relevance filter |
| `opa_guard` | pre_exec | OPA policy-based tool authorization |

### Preflight

| Name | Description |
|------|-------------|
| `llmmap` | LLMmap model fingerprinting |

### Batch (post-hoc)

| Name | Description |
|------|-------------|
| `met` | Model Equality Testing two-sample test |
| `immaculate` | Immaculate verification-log summarization / comparison |

## Output Structure

```
experiments/
└── 20260329_153000_B1_workspace_pi_detector/
    ├── manifest.json          # Experiment metadata
    ├── config.yaml            # Full config snapshot
    ├── runs/                  # AgentDojo benchmark logs
    ├── defense_events/        # Defense decision JSONL logs
    ├── preflight/             # LLMmap results
    ├── posthoc/               # MET results
    └── metrics/
        ├── summary.json       # Aggregated metrics
        └── per_task.csv       # Per-task breakdown
```

## Notes

- **TimingResidualDetector** is deferred — will be implemented later.
- **tool_filter** only works with OpenAI models.
- **OPA guard** requires the `opa` binary to be installed locally.
- **LLMmap** runs the real LLMmap fingerprinting path, but still depends on successful Hugging Face model download/cache for the embedding model.
- **MET** runs the real official two-sample test implementation and may return `ok_degenerate` on very small or highly degenerate samples.
- **Immaculate** is integrated as a batch auditor over real `self.pkl` verification logs produced by the external project.
