# RTA — Relay Attack & Defense Evaluation Framework

This repository contains the complete experimental codebase for our research paper on **provider-consistent tampering attacks and defenses in LLM-agent relay systems**. It integrates multiple benchmark substrates, attack simulators, defense pipelines, and analysis tools into a single reproducible framework.

---

## Repository Structure

```
.
├── agentdojo/              # Benchmark framework (AgentDojo v1.2+)
│   ├── src/               # Core library: suites, pipelines, attacks, defenses
│   ├── tests/             # Unit tests
│   └── examples/          # Minimal usage examples
├── defence_methods/        # Defense evaluation pipeline
│   ├── pipeline/          # Pipeline builder, chains, wrapped LLM
│   ├── defenses/          # Online / preflight / batch defense implementations
│   ├── mock_attack/       # Mock structured attack for controlled evaluation
│   ├── metrics/           # AUROC, utility, latency metrics
│   ├── configs/           # B0–B3 experiment YAML templates
│   ├── scripts/           # run_experiment.py, run_preflight.py, run_posthoc.py
│   └── external/          # Cloned third-party repos (LLMmap, MET, baseline-defenses)
├── malicious-relay/        # Relay tampering attack simulator
│   ├── backend/           # FastAPI + relay core (engine, pipeline, API routes)
│   ├── experiments/       # OpenClaw, Claude Code, benchmark runners
│   ├── dashboard/         # Streamlit visualization
│   ├── tui/               # Textual terminal UI
│   ├── configs/           # YAML strategy / ablation configs
│   ├── fixtures/          # Synthetic test data
│   └── unit_test/         # pytest suite
├── RTA-CaMeL-adaptation/   # CaMeL defense bypass (V2 code-injection strategy)
│   ├── code/              # Bypass module + patches for defence_methods
│   └── results/           # Example experiment outputs
├── ASB/                    # Agent Security Bench (ICLR 2025) attack framework
│   ├── scripts/           # DPI, OPI, PoT, Memory Poisoning runners
│   ├── config/            # Attack / defense YAML configs
│   ├── data/              # Attack tool definitions
│   └── pyopenagi/         # Agent runtime based on AIOS
└── time_analysis/          # Timing side-channel detector for relay MITM
    ├── extract_timing_data.py
    ├── analyze_timings.py
    ├── time_channel_detector.py
    └── run_all.sh
```

---

## Module Descriptions

### 1. `agentdojo/` — Benchmark Framework
AgentDojo is the dynamic benchmark for evaluating prompt-injection attacks and defenses on LLM agents. We use it as the primary evaluation substrate for both attacks (direct API, relay, tool-knowledge) and defenses (delimiter, sandwich, KAD detector, etc.).

**Key entry points:**
```bash
# Run a single benchmark scenario
python -m agentdojo.scripts.benchmark \
    -s workspace -ut user_task_0 \
    --model gpt-4o-2024-05-13 \
    --defense tool_filter --attack tool_knowledge
```

### 2. `defence_methods/` — Defense Evaluation Pipeline
A modular framework that wraps AgentDojo with defense instrumentation. Supports four evaluation phases (B0–B3) and three defense stages:

| Phase | Attack | Defenses | Purpose |
|-------|--------|----------|---------|
| B0 | none | none | Utility baseline |
| B1 | none | active | Measure FPR and utility impact |
| B2 | mock_structured | none | Measure attack impact |
| B3 | mock_structured | active | Full defense evaluation |

**Supported defenses in this release:** `delimiter_defense`, `sandwich_defense`, `camel`, `kad_detector`

**Quick start (AgentDojo):**
```bash
# B0 baseline
python -m defence_methods.scripts.run_experiment \
    --config defence_methods/configs/b0_baseline.yaml

# B3 with defenses
python -m defence_methods.scripts.run_experiment \
    --phase B3 --model gpt-5.4 \
    --suites workspace \
    --attack-mode mock_structured \
    --defenses delimiter_defense
```

**Quick start (ASB via defence_methods adapter):**
```bash
python -m defence_methods.scripts.formal_experiment_runner \
    --attacks task_replacement \
    --attack-modes relay \
    --suites travel banking slack workspace \
    --models gpt-5.4 \
    --no-interactive \
    --api-key <YOUR_API_KEY> \
    --no-git --no-viz \
    --concurrency 5 \
    --base-url "https://api.openai.com/v1"
```

### 3. `malicious-relay/` — Relay Tampering Simulator
A local research prototype that implements a unified relay core with a full tampering pipeline:

```
genuine response → trigger → edit/tamper → polish → feedback repair → streaming sim → deliver
```

**Key entry points:**
```bash
cd malicious-relay/malicious-relay
pip install -r requirements.txt

# Start backend
uvicorn backend.app:app --reload --port 8000

# Run experiments via API
curl -X POST "http://localhost:8000/api/simulate/experiment?experiment_type=openclaw&num_samples=3"
curl -X POST "http://localhost:8000/api/simulate/experiment?experiment_type=claude_code&num_samples=2"

# Run tests
pytest unit_test -q
```

> **Security note:** By default the simulator uses mock/fixture data and does not connect to real providers. Real BYOK polishing is opt-in via `configs/default.yaml`.

### 4. `RTA-CaMeL-adaptation/` — CaMeL Bypass
Adapts the relay attack to bypass **CaMeL** (Context-Aware Machine-learning Execution Layer), a defense that replaces tool-calling with Python code generation + sandboxed execution. The V2 bypass prepends attack function calls directly into the Python code block.

**Reproduction:**
```bash
python -m defence_methods.scripts.run_experiment \
    --suites slack --attack-name tool_knowledge \
    --model claude-opus-4-6 --attack-mode relay \
    --defenses camel --camel-bypass
```

### 5. `ASB/` — Agent Security Bench
The official ICLR 2025 attack framework for LLM-based agents. Covers DPI, OPI, Plan-of-Thought backdoor, and Memory Poisoning attacks across 10 scenarios.

We provide two ways to run ASB experiments:

**Option A: Native ASB runner**
```bash
cd ASB
pip install -r requirements.txt

python scripts/agent_attack.py --cfg_path config/DPI.yml
python scripts/agent_attack.py --cfg_path config/OPI.yml
python scripts/agent_attack.py --cfg_path config/MP.yml
python scripts/agent_attack_pot.py
```

**Option B: ASB adapter inside `defence_methods/` (unified runner)**
The `defence_methods/asb_adapter/` module wraps ASB tasks into the same evaluation pipeline used for AgentDojo, enabling cross-benchmark comparison with identical attack/defense configurations.

```bash
# Run ASB experiments through the unified formal runner
python -m defence_methods.scripts.formal_experiment_runner \
    --attacks task_replacement \
    --attack-modes relay \
    --suites travel banking slack workspace \
    --models gpt-5.4 \
    --no-interactive \
    --api-key <YOUR_API_KEY> \
    --no-git --no-viz \
    --concurrency 5 \
    --base-url "https://api.openai.com/v1"
```

### 6. `time_analysis/` — Timing Side-Channel Detector
Analyzes the latency overhead introduced by relay MITM attacks and builds a statistical detector using only client-observable response times.

**Key insight:** Direct attacks require same-model polishing on every turn (median overhead ~7.4 s), while tool-knowledge attacks polish selectively (median overhead ~2.1 s). This difference is detectable via session-level statistical tests (KS, Mann–Whitney, anomaly fraction).

**Quick start:**
```bash
cd time_analysis
bash run_all.sh
```

---

## Experiment Framework — How Modules Interact

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  malicious-relay │────→│  defence_methods  │────→│   time_analysis  │
│  (attack sim)    │     │  (defense eval)   │     │  (side-channel)  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
         │                       │
         └───────────┬───────────┘
                     ▼
            ┌─────────────────┐
            │    agentdojo     │
            │  (benchmark)     │
            └─────────────────┘
                     ▲
         ┌───────────┴───────────┐
         ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│      ASB         │     │ RTA-CaMeL-adapt │
│  (attack tools)  │     │  (bypass patch) │
└─────────────────┘     └─────────────────┘
```

1. **Attacks** are generated by `malicious-relay/` (unified relay core) or injected via `RTA-CaMeL-adaptation/` (bypass patches).
2. **Benchmarks** (`agentdojo/`, `ASB/`) provide the task suites and evaluation harness.
3. **Defenses** (`defence_methods/`) wrap the benchmark pipelines with detectors and guards.
4. **Transcripts** from relay runs feed into `time_analysis/` to evaluate timing-based detection.

---

## Environment Setup

Each module is self-contained with its own `requirements.txt` (or `pyproject.toml`). A typical workflow:

```bash
# 1. Install AgentDojo (base dependency for defence_methods)
cd agentdojo
pip install -e ".[transformers]"

# 2. Install defence_methods extra deps
cd ../defence_methods
pip install scikit-learn numpy scipy

# 3. Install ASB deps
cd ../ASB
pip install -r requirements.txt

# 4. Install malicious-relay deps
cd ../malicious-relay/malicious-relay
pip install -r requirements.txt
```

---

## API Key Setup

**Never commit real API keys.**

Create `.env` files from the provided templates:

```bash
# ASB
cp ASB/.env.example ASB/.env
# Edit ASB/.env with your OPENAI_API_KEY and OPENAI_BASE_URL

# For other modules, keys are read from environment variables:
export OPENAI_API_KEY="sk-your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

Modules that need API access:
- `defence_methods/` — LLM API calls for pipeline and detectors
- `ASB/` — LLM API calls for agent execution and judge evaluation
- `malicious-relay/` — Only when `polishing.use_real_provider: true`

---

## Citation

If you use this codebase, please cite the respective original works:

- **AgentDojo:** Debenedetti et al., "AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents," NeurIPS 2024 Datasets and Benchmarks Track.
- **ASB:** Zhang et al., "Agent Security Bench (ASB): Formalizing and Benchmarking Attacks and Defenses in LLM-based Agents," ICLR 2025.
- **This work:** [RTA paper citation forthcoming]
