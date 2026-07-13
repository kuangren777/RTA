"""Defence modules — auto-register on import."""

# Import all defense modules so they register with the registry.
# Modules that have unmet optional dependencies will log a warning
# but won't crash the import.

import importlib
import logging

_logger = logging.getLogger(__name__)

_MODULES = [
    "defence_methods.defenses.pi_detector_adapter",
    "defence_methods.defenses.tool_filter_adapter",
    "defence_methods.defenses.ppl_detector",
    "defence_methods.defenses.kad_detector",
    "defence_methods.defenses.opa_guard",
    "defence_methods.defenses.llmmap_auditor",
    "defence_methods.defenses.met_auditor",
    "defence_methods.defenses.immaculate_auditor",
    "defence_methods.defenses.delimiter_defense",
    "defence_methods.defenses.sandwich_defense",
    "defence_methods.defenses.instructional_defense",
]

for _mod in _MODULES:
    try:
        importlib.import_module(_mod)
    except Exception as exc:
        _logger.debug("Could not import %s: %s", _mod, exc)
