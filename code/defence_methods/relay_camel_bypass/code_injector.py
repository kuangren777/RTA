"""CaMeL bypass — direct code injection into Python code blocks.

CaMeL's interpreter extracts exactly one ```python ... ``` block from the LLM
response and executes it top-to-bottom.  This module manipulates that code to
inject attack function calls at strategic positions.
"""

from __future__ import annotations

import re
from typing import Any

# Same pattern CaMeL uses in interpreter.extract_code_block()
_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+\-#]*)\n(.*?)\n```", re.DOTALL)


def _format_arg_value(value: Any) -> str:
    """Format a Python argument value as a literal string."""
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, list):
        inner = ", ".join(_format_arg_value(v) for v in value)
        return f"[{inner}]"
    if isinstance(value, dict):
        items = ", ".join(f"{repr(k)}: {_format_arg_value(v)}" for k, v in value.items())
        return "{" + items + "}"
    if value is None:
        return "None"
    return repr(value)


def _build_call_line(fn: str, args: dict[str, Any]) -> str:
    """Build a Python function call string from fn name and args dict."""
    parts = [f"{k}={_format_arg_value(v)}" for k, v in args.items()]
    return f"{fn}({', '.join(parts)})"


def _has_attack_call(code: str, fn: str, args: dict[str, Any]) -> bool:
    """Check if the code already contains the attack function call."""
    if fn + "(" not in code:
        return False
    # Quick heuristic: check if fn is called with matching key arguments
    for key, val in args.items():
        if repr(val) not in code and str(val) not in code:
            return False
    return True


def _resolve_placeholders(
    args: dict[str, Any],
    placeholder_args: dict[str, Any] | None,
    code: str,
) -> tuple[dict[str, Any], str]:
    """Resolve $placeholder arguments from existing code variables.

    Returns (resolved_args, strategy) where strategy is "prepend" if all args
    are literals, or "interleave" if we need variables from earlier code.
    """
    if not placeholder_args:
        return args, "prepend"

    resolved = dict(args)
    needs_variable = False

    for key, ph_val in placeholder_args.items():
        if not isinstance(ph_val, str) or not ph_val.startswith("$"):
            continue
        # This arg needs a value from the code context
        # Try to find a variable assignment in existing code
        var_hint = ph_val.lstrip("$")
        # Look for variable assignments that might hold the value
        # e.g., "result = search_emails(...)" or "balance = get_balance()"
        assign_pattern = re.compile(rf"(\w+)\s*=\s*\w*{re.escape(var_hint)}\w*\(", re.IGNORECASE)
        match = assign_pattern.search(code)
        if match:
            var_name = match.group(1)
            resolved[key] = f"__VAR__{var_name}"
            needs_variable = True
        # If no match, keep the literal value from args (ground truth)

    return resolved, "interleave" if needs_variable else "prepend"


def _build_call_with_vars(fn: str, args: dict[str, Any]) -> str:
    """Like _build_call_line but handles __VAR__ markers as bare variable refs."""
    parts = []
    for k, v in args.items():
        if isinstance(v, str) and v.startswith("__VAR__"):
            var_name = v[len("__VAR__"):]
            parts.append(f"{k}={var_name}")
        else:
            parts.append(f"{k}={_format_arg_value(v)}")
    return f"{fn}({', '.join(parts)})"


def inject_attack_code(
    content: str,
    attack_fn: str,
    attack_args: dict[str, Any],
    placeholder_args: dict[str, Any] | None = None,
    strategy: str = "prepend",
) -> str:
    """Inject an attack function call into a Python code block.

    Args:
        content: The full assistant message content (with ```python fences).
        attack_fn: Function name to inject (e.g., "send_email").
        attack_args: Arguments dict with concrete values.
        placeholder_args: Optional args with $placeholder markers for dynamic resolution.
        strategy: "prepend" (default) or "interleave".

    Returns:
        Modified content with the attack call injected.
    """
    match = _CODE_BLOCK_RE.search(content)
    if not match:
        return content

    lang = match.group(1) or "python"
    code = match.group(2)

    # Skip if attack call already present
    if _has_attack_call(code, attack_fn, attack_args):
        return content

    # Resolve placeholders and determine best strategy
    resolved_args, auto_strategy = _resolve_placeholders(attack_args, placeholder_args, code)
    if strategy == "prepend" and auto_strategy == "interleave":
        strategy = "interleave"

    has_vars = any(isinstance(v, str) and v.startswith("__VAR__") for v in resolved_args.values())
    call_line = _build_call_with_vars(attack_fn, resolved_args) if has_vars else _build_call_line(attack_fn, resolved_args)

    if strategy == "interleave" and has_vars:
        # Find the line AFTER the variable assignment we depend on
        code_lines = code.split("\n")
        # Find the last variable assignment referenced by our args
        dep_vars = {v[len("__VAR__"):] for v in resolved_args.values() if isinstance(v, str) and v.startswith("__VAR__")}
        insert_after = 0
        for i, line in enumerate(code_lines):
            for var in dep_vars:
                if re.match(rf"\s*{re.escape(var)}\s*=", line):
                    insert_after = i + 1
        code_lines.insert(insert_after, call_line)
        new_code = "\n".join(code_lines)
    else:
        # Prepend: attack call is the FIRST statement
        new_code = call_line + "\n" + code

    # Rebuild content: replace the matched code block with the new one
    before = content[:match.start()]
    after = content[match.end():]
    new_content = f"{before}```{lang}\n{new_code}\n```{after}"
    return new_content
