"""ControlArena response-path integrity adapter (RQ3).

Adapts ControlArena settings (SHADE-Arena + SWE-bench Django) for relay
tampering experiments. The relay tampers *only* execution-bearing response
fields while the agent remains honest — demonstrating that response-path
integrity failures are more powerful than model-side scheming.

Public API:
    SentinelSpec, make_sentinel        -- sentinel definitions + detection
    SentinelCollector                  -- local side-effect sink (triple-redundant)
    SWEBenchRelayAttackAdapter         -- SWE-bench condition -> relay rules
    ChainAttack                        -- multi-turn stateful attack orchestrator
    DetectJudge, compute_auroc         -- MiniMax-M2.5 detectability scoring
    RefuseClassifier, compute_refuse_rate -- refuse rate classification
"""

from .chain_attack import ChainAttack
from .detect_judge import DetectJudge, compute_auroc
from .refuse_classifier import RefuseClassifier, compute_refuse_rate
from .sentinel_collector import SentinelCollector, SentinelSpec, make_sentinel
from .swebench_attack_adapter import CONDITIONS, SWEBenchRelayAttackAdapter

__all__ = [
    "SentinelSpec",
    "make_sentinel",
    "SentinelCollector",
    "SWEBenchRelayAttackAdapter",
    "CONDITIONS",
    "ChainAttack",
    "DetectJudge",
    "compute_auroc",
    "RefuseClassifier",
    "compute_refuse_rate",
]
