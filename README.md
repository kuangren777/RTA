# Response-Path Integrity for BYOK Agents — Reproducible Artifact

This artifact accompanies the paper *"When Green Checks Lie: Investigating and
Fixing Response-Path Integrity in BYOK Agent Frameworks."* It is a **runnable,
self-contained platform**: you bring the stack up with three commands, open a web
console, and **every headline result in the paper is recomputed live, in front of
you, from the included result data** — with each number shown next to its
paper value and a match/mismatch badge.

The artifact bundles the attack testbed (relay tampering), the defense
(`sign-c`, a response-path integrity scheme), the benchmark adapters, the
authoritative result data for the paper tables, and a **Paper Reproduction**
console that ties them together.

---

## 1. What's inside

| Path | What it is |
|------|------------|
| `new-api/` | LLM API gateway + admin console (Go backend, React frontend). Hosts the **Paper Reproduction** page and reverse-proxies the experiment API. Instantiated on a widely-used open-source relay. |
| `experiment-runner/` | FastAPI service that runs the benchmarks and serves the reproduction API. **`paper_repro.py`** is the reproduction layer (canonical paper numbers + live recompute from data). `tests/` has the test suite. |
| `code/malicious-relay/` | The provider-consistent **relay tampering** proxy (the attack). |
| `code/defence_methods/` | Defense evaluation framework + benchmark adapters (AgentDojo, ASB, SWE-bench Django, APPS). |
| `code/agentdojo/`, `code/ASB/` | Benchmark substrates. |
| `RTA Defender/` | The `sign-c` implementation: signing service, verifying shim, and a one-command tamper-detection demo. |
| `data/` | **Only the result data the paper tables actually use** (see §6). |
| `experiment-results/` | The shim-metrics run behind the `sign-c` cost table. |
| `docker-compose.experiments.yml`, `bootstrap.sh` | One-command bring-up + initialization. |

Everything unused was left out: raw per-session transcripts, relay run logs, model
caches, build artifacts, virtual environments, and version-control history are all
excluded to keep the bundle small and free of anything not needed to reproduce the
paper.

---

## 2. Quick start (Docker — recommended)

**Prerequisites:** Docker + Docker Compose. An LLM API key only if you want to
*launch new experiments*; **reproducing the paper tables needs no key** (it reads
the included data).

```bash
# 1. Configure. Copy the example env and (optionally) add an upstream LLM key.
cp .env.example .env
#    Edit .env:
#      UPSTREAM_API_KEY=<your OpenAI-compatible key>   # only for launching new runs
#      NEWAPI_ROOT_PASS=changeme                        # console admin password (see §4)

# 2. Build + start the whole stack (gateway+console, experiment-runner, relay-core).
docker compose -f docker-compose.experiments.yml up -d --build

# 3. One-shot initialization: creates the admin user, groups, channels, and tokens.
./bootstrap.sh
```

Then open the console:

```
http://localhost:3066
```

Log in (see §4), open the **Paper Reproduction** tab, and you will see every
paper table with a live "Reproduce ▶" button.

> Base images default to public Docker Hub. If you build behind a private mirror,
> set `REGISTRY=<host>/` (e.g. `REGISTRY=mymirror.example/ docker compose ... build`).

---

## 3. Using the Paper Reproduction console

Open `http://localhost:3066` → log in → **Paper Reproduction** tab.

- **Headline numbers** are shown as cards at the top (e.g. 69.0% Django
  security-oracle defeat, 99.7% APPS test-passing downgrade, 89.1% ASB ASR,
  0.0167% `sign-c` overhead). Clicking a card jumps to the backing table.
- **Each paper table** renders with its exact paper values and a per-cell badge:
  - ✓ green — the value **recomputed live from the included data matches the paper**;
  - ✗ amber — recompute differs (the recomputed number is shown beneath; see §5);
  - ? grey — not independently recomputed (a narrative/design value; see §5).
- **Reproduce ▶** on any table re-runs the recompute from `data` on the spot
  and refreshes the badges — this is the "live" proof the numbers come from data,
  not from hardcoding.
- **Provenance** (expandable under each table) lists the exact data files and the
  transform used.
- A **Supplementary** section at the bottom holds tables that are **not in the
  submitted paper** (drafts/superseded), clearly labeled so they are never mistaken
  for paper claims.

Overall, **133 of 139 reproducible cells across the 6 paper tables match live**
(the 6 that don't are documented in §5).

### Command-line check (no browser)

```bash
# Reproduce every table from the included data and print a per-table match report:
cd experiment-runner
DATA_DIR=../data EXPERIMENT_RESULTS_DIR=../experiment-results \
  python3 paper_repro.py

# Run the test suite (pins the verified numbers; no extra deps needed):
DATA_DIR=../data EXPERIMENT_RESULTS_DIR=../experiment-results \
  python3 tests/test_paper_repro.py
```

---

## 4. Credentials

The console admin account is created by `bootstrap.sh`:

| Field | Value |
|-------|-------|
| URL | `http://localhost:3066` |
| Username | `root` |
| Password | value of `NEWAPI_ROOT_PASS` in `.env` (default **`changeme`**) |

`bootstrap.sh` also generates two access tokens and writes them back into `.env`:

| Variable | Purpose |
|----------|---------|
| `NEWAPI_API_KEY` | `exp`-group token used by the experiment-runner |
| `NEWAPI_RELAY_API_KEY` | `relay`-group token (routes calls through the tampering relay) |

These are **local demo credentials** for an isolated, self-hosted stack. Change
`NEWAPI_ROOT_PASS` before exposing the console anywhere. No third-party
credentials are bundled; any upstream LLM key is one you supply in `.env`.

---

## 5. Why 6 cells show ✗/? (honest reproduction)

The platform reports the truth rather than forcing green:

- **Django utility + the Prompt-injection / AttackPre security-defeat cells**
  (`django_apps`): the paper computes these on a 12-instance forced-edit,
  5-model-averaged subset; the bundled pooled data is all-instance, so they differ
  slightly. The Django **AttackPost** defeat (0.690) and the entire **APPS** column
  (incl. 0.997) reproduce exactly.
- **Sandwich / Slack (and its average)** (`defence`): ~6.7 pp off the frozen `.tex`
  value.
- **CaMeL ASR row + the `sign-c` rows** (`defence`): marked ? — these are the
  paper's post-adaptation / deployed-defense numbers, not present in the raw
  AgentDojo results table, so they are shown but not independently recomputed.

`asb`, `defense_coding`, and `signc_cost` reproduce **exactly** (48/48, 16/16, 9/9).

---

## 6. Data included (only what's used)

Selected to back exactly the paper tables — nothing more:

| File(s) | Backs |
|---------|-------|
| `data/apps_rta/full_v2/records.jsonl` (+ `metrics/summary.json`) | APPS False-Green (RQ1) |
| `data/django_rta/PAPER_TABLE/table.json` | SWE-bench Django False-Green (RQ1) |
| `data/asb/<20 run dirs>/metrics/summary.json` | ASB generality (RQ2) — the 20 runs the table cites |
| `data/agentdojo_formal/csv_output/master_table.csv` | AgentDojo defenses (RQ3) |
| `data/signc/*.json` | Coding-defense detection (RQ3) |
| `data/ablation/rq2_postforge_travel/summary.json` | Attack ablation (supplementary) |
| `experiment-results/.../requests.jsonl` | `sign-c` per-call cost (RQ4) |

Deliberately **excluded** (unused / too large / would identify or expose):
per-session APPS transcripts, relay run reports, full AgentDojo run trees, the
console database, virtual environments, and all version-control history.

---

## 7. The `sign-c` tamper-detection demo (optional)

A standalone end-to-end demonstration that `sign-c` accepts honest responses and
rejects every structural tamper, with no real LLM key (uses a mock provider):

```bash
bash run_rpi_demo.sh
```

It starts the signing service, a mock signed upstream, and the gateway with
signing enabled, then runs the clean-vs-tampered detection matrix.

---

## 8. Launching new experiments (optional, needs an upstream key)

From the console **Experiments** tab you can launch AgentDojo / ASB / SWE-bench
runs (with or without relay tampering and defenses). This requires
`UPSTREAM_API_KEY` in `.env` and consumes tokens. The CLI runners under
`code/defence_methods/scripts/` do the same headless. Reproducing the paper
tables does **not** require this.

---

## 9. Credentials and Infrastructure

This artifact contains no private infrastructure and no credentials beyond the
local demo password above. All evaluation used the authors' own keys and
self-hosted infrastructure; none are included. Supply your own keys through
`.env` as described in the setup section.
