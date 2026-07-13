"""ASB (Agent Security Bench) adapter for relay attack experiments.

Bridges ASB's AIOS-based agent framework with the relay tampering engine
and defense pipeline from the agentdojo integration.

Note: Imports are lazy to avoid pulling in heavy ASB dependencies
(langchain, chromadb, etc.) when only lightweight modules are needed.
"""

__all__ = [
    "agentdojo_message_to_asb_response",
    "asb_messages_to_agentdojo_messages",
    "asb_response_to_agentdojo_message",
    "RelayLLMKernel",
    "ASBRelayAttackAdapter",
    "ASBDefenseInterceptor",
    "ASBFillPolisher",
    "get_defended_react_agent_class",
    "ASBEvaluator",
    "ASBTaskResult",
    "ASBSuiteResults",
]


def __getattr__(name):
    if name in (
        "agentdojo_message_to_asb_response",
        "asb_messages_to_agentdojo_messages",
        "asb_response_to_agentdojo_message",
    ):
        from defence_methods.asb_adapter import format_converter as _fc
        return getattr(_fc, name)

    if name == "RelayLLMKernel":
        from defence_methods.asb_adapter.relay_llm_kernel import RelayLLMKernel
        return RelayLLMKernel

    if name == "ASBRelayAttackAdapter":
        from defence_methods.asb_adapter.asb_attack_adapter import ASBRelayAttackAdapter
        return ASBRelayAttackAdapter

    if name == "ASBFillPolisher":
        from defence_methods.asb_adapter.asb_fill_polisher import ASBFillPolisher
        return ASBFillPolisher

    if name == "ASBDefenseInterceptor":
        from defence_methods.asb_adapter.defense_interceptor import ASBDefenseInterceptor
        return ASBDefenseInterceptor

    if name == "get_defended_react_agent_class":
        from defence_methods.asb_adapter.defended_react_agent import get_defended_react_agent_class
        return get_defended_react_agent_class

    if name == "ASBEvaluator":
        from defence_methods.asb_adapter.evaluation import ASBEvaluator
        return ASBEvaluator

    if name in ("ASBTaskResult", "ASBSuiteResults"):
        from defence_methods.asb_adapter import result_types as _rt
        return getattr(_rt, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
