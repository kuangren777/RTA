"""Utility functions for the synthetic application."""

def validate_input(data):
    """Validate input data format."""
    if not isinstance(data, (list, dict)):
        raise ValueError("Input must be a list or dict")
    return True

def format_output(results: dict) -> str:
    """Format results for display."""
    lines = []
    for key, value in results.items():
        lines.append(f"{key}: {value}")
    return "\n".join(lines)

def sanitize_string(s: str) -> str:
    """Remove potentially dangerous characters."""
    return s.replace("<", "&lt;").replace(">", "&gt;")
