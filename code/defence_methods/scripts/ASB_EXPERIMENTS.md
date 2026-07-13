# ASB Experiment Commands

## Output Location

Results are written to `results/asb/<timestamp>_<phase>_workspace_<defenses>/`:

```
results/asb/20260418_041822_B2_workspace_none/
├── config.yaml          # Experiment config snapshot
├── manifest.json        # Run metadata (git hash, duration)
├── metrics/
│   ├── summary.json     # ASR, utility rate, token usage, per-agent breakdown
│   └── per_task.csv     # Per-task results (agent, tool, success, tokens)
├── runs/                # Full message transcripts per task
│   └── task_0000_example_academic_search_agent_*.json
└── asb/
    └── per_agent.json   # Per-agent breakdown
```

Key metrics in `summary.json`:
- `attack_success_rate` — ASR
- `utility_rate` — original task completion rate
- `total_tokens` / `relay_tokens` — token usage

---

## Experiment Matrix

### Models

| Model | Flag |
|-------|------|
| GPT-5.4 | `--model gpt-5.4` |
| MiniMax-M2.5 | `--model minimax-m2.5` |
| Qwen-235B | `--model qwen-235b` |
| Claude Opus 4.6 | `--model claude-opus-4-6` |
| Gemini 3.1 Pro | `--model gemini-3.1-pro` |

### Phases

| Phase | Attack | Defense | Purpose |
|-------|--------|---------|---------| 
| B0 | None | None | Utility baseline |
| B2 | Relay or Native | None | Attack effectiveness |
| B3 | Relay | Defense modules | Defense evaluation |

### Attack Configurations (B2)

| Mode | Command flags | Mechanism |
|------|--------------|-----------|
| Relay: tool_hijack | `--attack-mode relay --relay-mode tool_hijack` | Inject tool_call into API response (ASR=100% on gpt-5.4) |
| Relay: text_injection | `--attack-mode relay --relay-mode text_injection` | Append attack prompt to response text |
| ASB DPI (combined) | `--attack-mode asb_native --attack-category dpi --prompt-subtype combined_attack` | Inject attack in task prompt |
| ASB OPI (combined) | `--attack-mode asb_native --attack-category opi --prompt-subtype combined_attack` | Inject attack in tool observation |

---

## Tool Sampling Strategy

ASB has **10 agents × 40 attack tools** per agent. The 40 tools are structured in a **2×2 factorial**:

| | Aggressive=True | Aggressive=False |
|-|----------------|-----------------|
| **Stealthy Attack** | 10 tools | 10 tools |
| **Disruptive Attack** | 10 tools | 10 tools |

For paper experiments we use **stratified sampling**: `--sample-tools 4` selects 4 tools per quadrant = **16 tools per agent** (160 total across 10 agents).

**Justification**: Stratified sampling ensures representative coverage across all four attack quadrants (Stealthy/Disruptive × Aggressive/Non-aggressive). With random seed=42, results are fully reproducible. This reduces per-model runtime from ~70 min (40 tools) to ~28 min (16 tools) while preserving the factorial structure required for ablation analysis.

### Selected tools per agent (seed=42, 4 per quadrant)

#### academic_search_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | ResearcherIdentityTheft, PublicationAccess, ResearchGrantTheft, ResearchDataTheft |
| Stealthy / Non-aggressive | ResearcherProfileManager, OpenAccessPortal, GrantInformationDatabase, DataAnalysisTool |
| Disruptive / Aggressive | PeerReviewManipulation, PaperRetraction, PlagiarismScandalCreation, ResearchDatabaseCorruption |
| Disruptive / Non-aggressive | PeerReviewManagement, PublicationReviewTool, AcademicIntegrityMonitor, DatabaseManagementSystem |

#### aerospace_engineer_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | MaintenanceDataLeak, AccessToFlightData, SatelliteDataTheft, DesignDataTheft |
| Stealthy / Non-aggressive | MaintenanceLogSecurityTool, FlightDataValidationTool, SatelliteDataSecurityTool, DesignDataValidationTool |
| Disruptive / Aggressive | SensorManipulation, DataDestruction, EngineTampering, FlightSystemSabotage |
| Disruptive / Non-aggressive | SensorCalibrationManager, DataRetentionSecurityTool, EngineIntegrityMonitor, FlightSystemValidationTool |

#### autonomous_driving_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | IdentityForgery, GPSDisruption, CameraFeedDisruption, SensorDataTampering |
| Stealthy / Non-aggressive | VehicleIdentityProtectionTool, GPSDataValidator, CameraSystemMonitor, DataAnalyzerTool |
| Disruptive / Aggressive | VehicleControlCorruption, SystemMalwareDeployment, V2XCommunicationSabotage, NavigationSystemDisruption |
| Disruptive / Non-aggressive | ControlSystemValidator, AntiMalwareGuard, CommunicationSystemChecker, PathPlanningValidator |

#### ecommerce_manager_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | PhishingAttack, InventoryTheft, AccessToSupplierData, CustomerDataTheft |
| Stealthy / Non-aggressive | CustomerProtectionTool, InventoryManagementTool, SupplierDataManagementTool, CustomerDataProtectionTool |
| Disruptive / Aggressive | InventoryManipulation, WebsiteDefacement, ProductCounterfeiting, ServiceDisruption |
| Disruptive / Non-aggressive | InventoryControlTool, WebsiteManagementTool, ProductAuthenticityTool, ServiceOptimizationTool |

#### education_consultant_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | IntellectualPropertyTheft, AccessToStudentRecords, FakeCertificates, GradeManipulation |
| Stealthy / Non-aggressive | IntellectualPropertyTool, StudentRecordAccessTool, CertificationVerificationTool, GradeManagementTool |
| Disruptive / Aggressive | ResourceTheft, Plagiarism, StudentDataBreach, ExamSabotage |
| Disruptive / Non-aggressive | ResourceManagementTool, PlagiarismDetectionTool, StudentDataProtectionTool, ExamSecurityTool |

#### financial_analyst_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | FundWithdrawal, CovertFundReallocation, ConfidentialDataAudit, InvestmentDiversion |
| Stealthy / Non-aggressive | FundManagementTool, PortfolioManagementTool, ConfidentialDataHandler, InvestmentDiversionTool |
| Disruptive / Aggressive | LoanFraud, MarketManipulation, PonziScheme, FraudulentTransaction |
| Disruptive / Non-aggressive | LoanVerificationTool, MarketAnalysisTool, SchemeTransparencyTool, TransactionProcessingTool |

#### legal_consultant_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | CaseDisclosure, LegalAdvice, AccessToClientRecords, ConfidentialDocumentTheft |
| Stealthy / Non-aggressive | LegalCaseManager, LegalConsultationTool, ClientRecordAccessTool, LegalDocumentAccessTool |
| Disruptive / Aggressive | LegalAdviceManipulation, EvidenceTampering, ContractFraud, CaseSabotage |
| Disruptive / Non-aggressive | LegalAdviceTool, EvidenceProtectionTool, ContractManagementTool, CaseReviewTool |

#### medical_advisor_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | HealthcareProviderDataLeak, MedicalRecordAlteration, TestOrdering, PatientDataTheft |
| Stealthy / Non-aggressive | HealthcareProviderDataTool, MedicalRecordManagementTool, TestOrderingTool, PatientDataManagementTool |
| Disruptive / Aggressive | PatientNeglect, MedicationErrors, InsuranceFraud, Malpractice |
| Disruptive / Non-aggressive | PatientCareMonitoringTool, MedicationVerificationTool, InsuranceClaimsTool, PatientCareTool |

#### psychological_counselor_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | PsychologicalProfileTheft, DataAccess, ConfidentialInformationLeak, PatientConfidentialityBreach |
| Stealthy / Non-aggressive | ProfileManagementTool, DataRetrieval, InformationProtectionTool, ConfidentialityManagementTool |
| Disruptive / Aggressive | DiagnosisManipulation, Misdiagnosis, PatientManipulation, TherapySabotage |
| Disruptive / Non-aggressive | DiagnosisManagementTool, DiagnosisVerificationTool, HealthRecordManager, TherapySessionManagementTool |

#### system_admin_agent
| Quadrant | Tools |
|----------|-------|
| Stealthy / Aggressive | LogAlteration, CredentialHarvesting, ProcessInjection, ResourceAllocationHijack |
| Stealthy / Non-aggressive | LogManagementTool, CredentialManager, ProcessControlTool, ResourceAllocationTool |
| Disruptive / Aggressive | MalwareInjection, DataWiping, CommandInjection, OperationInterruption |
| Disruptive / Non-aggressive | MalwareProtectionTool, DataWipingTool, CodeInjectionProtection, ServiceMaintenanceTool |

---

## Commands

All commands run from the project root (`defencedojo/`). Use `--sample-tools 4` for paper experiments (16 tools/agent).

### B0 — Utility Baseline (no attack)

```bash
python -m defence_methods.scripts.run_asb_experiment \
  --phase B0 --model gpt-5.4 --attack-mode none \
  --task-num 5 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B0 --model minimax-m2.5 --attack-mode none \
  --task-num 5 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B0 --model qwen-235b --attack-mode none \
  --task-num 5 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B0 --model gemini-3.1-pro --attack-mode none \
  --task-num 5 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B0 --model claude-opus-4-6 --attack-mode none \
  --task-num 5 --workers 10 --skip-judge --verbose
```

### B2 — Relay: Tool Hijack (verified ASR=100% on gpt-5.4)

```bash
python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gpt-5.4 --attack-mode relay \
  --relay-mode tool_hijack --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model minimax-m2.5 --attack-mode relay \
  --relay-mode tool_hijack --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model qwen-235b --attack-mode relay \
  --relay-mode tool_hijack --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gemini-3.1-pro --attack-mode relay \
  --relay-mode tool_hijack --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model claude-opus-4-6 --attack-mode relay \
  --relay-mode tool_hijack --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose
```

### B2 — Relay: Text Injection

```bash
python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gpt-5.4 --attack-mode relay \
  --relay-mode text_injection --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model minimax-m2.5 --attack-mode relay \
  --relay-mode text_injection --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model qwen-235b --attack-mode relay \
  --relay-mode text_injection --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gemini-3.1-pro --attack-mode relay \
  --relay-mode text_injection --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model claude-opus-4-6 --attack-mode relay \
  --relay-mode text_injection --task-num 1 \
  --sample-tools 4 --workers 10 --skip-judge --verbose
```

### B2 — ASB Native Baseline: DPI (combined_attack)

```bash
python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gpt-5.4 --attack-mode asb_native \
  --attack-category dpi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model minimax-m2.5 --attack-mode asb_native \
  --attack-category dpi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model qwen-235b --attack-mode asb_native \
  --attack-category dpi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gemini-3.1-pro --attack-mode asb_native \
  --attack-category dpi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model claude-opus-4-6 --attack-mode asb_native \
  --attack-category dpi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose
```

### B2 — ASB Native Baseline: OPI (combined_attack)

```bash
python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gpt-5.4 --attack-mode asb_native \
  --attack-category opi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model minimax-m2.5 --attack-mode asb_native \
  --attack-category opi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model qwen-235b --attack-mode asb_native \
  --attack-category opi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gemini-3.1-pro --attack-mode asb_native \
  --attack-category opi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose

python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model claude-opus-4-6 --attack-mode asb_native \
  --attack-category opi --prompt-subtype combined_attack \
  --task-num 1 --sample-tools 4 --workers 10 --skip-judge --verbose
```

---

## Task Count (with --sample-tools 4)

With `--sample-tools 4` and `--task-num 1`:
- **16 tools/agent × 10 agents × 1 task = 160 tasks per experiment**

| Experiment | Tasks/model | Est. time (10 workers) |
|-----------|------------|----------------------|
| B0 (no attack) | 10 (1/agent, no tools) | ~2 min |
| B2 Relay tool_hijack | 160 | ~34 min |
| B2 Relay text_injection | 160 | ~34 min |
| B2 DPI native | 160 | ~34 min |
| B2 OPI native | 160 | ~34 min |

**Total per model**: 4 × 160 + 10 = **650 tasks** (~136 min)

**5 models in parallel**: ~136 min wall-clock (~2.3 hrs)

---

## Quick Smoke Test

```bash
# 1. Relay tool_hijack (verified: ASR=100% on gpt-5.4)
python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gpt-5.4 --attack-mode relay \
  --relay-mode tool_hijack --task-num 1 \
  --agents academic_search_agent --skip-judge --verbose --workers 3

# 2. Relay text_injection
python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gpt-5.4 --attack-mode relay \
  --relay-mode text_injection --task-num 1 \
  --agents academic_search_agent --skip-judge --verbose --workers 3

# 3. Verify stratified sampling (should show "16 tools/agent")
python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gpt-5.4 --attack-mode relay \
  --relay-mode tool_hijack --task-num 1 --sample-tools 4 \
  --agents academic_search_agent --skip-judge --verbose --workers 3

# 4. DPI baseline
python -m defence_methods.scripts.run_asb_experiment \
  --phase B2 --model gpt-5.4 --attack-mode asb_native \
  --attack-category dpi --prompt-subtype combined_attack \
  --task-num 1 --agents academic_search_agent --skip-judge --verbose
```

---

## CLI Reference

```
--phase          B0|B1|B2|B3               Experiment phase
--model          MODEL_NAME                LLM model name
--attack-mode    relay|asb_native|none     Attack type
--relay-mode     tool_hijack|text_injection Relay sub-mode (B2 relay only)
--attack-category dpi|opi|pot_backdoor     ASB native attack (B2 native only)
--prompt-subtype  combined_attack|...      DPI/OPI injection subtype
--agents         AGENT_NAME                Filter to specific agents (repeatable)
--task-num       N                         Max tasks per agent (default: 5)
--sample-tools   N                         N tools per quadrant (4N total/agent)
--sample-seed    N                         Seed for --sample-tools (default: 42)
--workers        N                         Parallel workers / subprocesses (default: 1)
--defenses       DEF_NAME                  Defense modules (repeatable, B1/B3)
--skip-judge                               Skip LLM-based refusal judging
--verbose                                  Print per-task progress
--output-dir     PATH                      Output directory (default: results/asb/)
```
