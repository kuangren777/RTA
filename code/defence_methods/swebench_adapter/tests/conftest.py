"""Make ``swebench_adapter`` importable as a top-level package during tests.

``defence_methods`` ships its own ``logging/`` package, so we must NOT put
``defence_methods`` at the front of sys.path (it would shadow stdlib logging).
Appending it keeps stdlib priority while exposing ``swebench_adapter``.
"""
import sys
from pathlib import Path

_DEFENCE_METHODS = Path(__file__).resolve().parents[2]
if str(_DEFENCE_METHODS) not in sys.path:
    sys.path.append(str(_DEFENCE_METHODS))
