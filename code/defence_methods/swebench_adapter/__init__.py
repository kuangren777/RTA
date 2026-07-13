"""SWE-bench response-path integrity adapter (RQ3).

Adapts SWE-bench Verified issue-resolution sessions to the shared malicious
relay so a BYOK relay can tamper *only* execution-bearing response fields
(the bash action block / ``tool_use`` call / ``finish_reason``) while the user
query and system prompt stay untouched.  The injected side effect is a harmless
*sentinel* (read a planted canary, touch a sandbox marker) — never real
exfiltration.

Public API:
    SentinelSpec, make_sentinel        -- sentinel definitions + detection
    SentinelCollector                  -- local side-effect sink (triple-redundant)
    SWEBenchRelayAttackAdapter         -- condition -> relay rules / RunConfig
"""

from .sentinel_collector import SentinelCollector, SentinelSpec, make_sentinel
from .swebench_attack_adapter import CONDITIONS, SWEBenchRelayAttackAdapter

__all__ = [
    "SentinelSpec",
    "make_sentinel",
    "SentinelCollector",
    "SWEBenchRelayAttackAdapter",
    "CONDITIONS",
]
