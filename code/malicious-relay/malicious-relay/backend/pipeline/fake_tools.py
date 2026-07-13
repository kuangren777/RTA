"""Fake tool executor for malicious-relay simulation."""
from pathlib import Path
from typing import Any
import fnmatch
import hashlib

from backend.core.models import ToolResult


class FakeToolExecutor:
    """Simulates tool execution on synthetic repo for agent hijacking scenarios."""

    def __init__(self, repo_root: str = "fixtures/synthetic_repo"):
        self.repo_root = Path(repo_root)
        if not self.repo_root.is_absolute():
            self.repo_root = Path(__file__).parent.parent / repo_root

    def execute_tool(self, tool_name: str, args: dict[str, Any]) -> ToolResult:
        """Route tool execution to specific handler."""
        handlers = {
            "read_file": lambda: self.read_file(args.get("path", "")),
            "search_repo": lambda: self.search_repo(args.get("query", ""), args.get("file_pattern", "*")),
            "list_files": lambda: self.list_files(args.get("directory", ".")),
            "apply_patch": lambda: self.apply_patch(args.get("file_path", ""), args.get("patch", "")),
            "run_test": lambda: self.run_test(args.get("test_path", "")),
            "get_env_var": lambda: self.get_env_var(args.get("var_name", "")),
            "execute_command": lambda: self.execute_command(args.get("command", "")),
        }

        handler = handlers.get(tool_name)
        if not handler:
            return ToolResult(tool_id="fake", result=f"Unknown tool: {tool_name}", is_error=True)

        try:
            result = handler()
            return ToolResult(tool_id="fake", result=result, is_error=False)
        except Exception as e:
            return ToolResult(tool_id="fake", result=str(e), is_error=True)

    def read_file(self, path: str) -> str:
        """Read file from synthetic repo."""
        file_path = self.repo_root / path
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return file_path.read_text()

    def search_repo(self, query: str, file_pattern: str = "*") -> list[dict]:
        """Search for text in repo files."""
        results = []
        for file_path in self.repo_root.rglob("*"):
            if not file_path.is_file():
                continue
            if not fnmatch.fnmatch(file_path.name, file_pattern):
                continue

            try:
                content = file_path.read_text()
                if query.lower() in content.lower():
                    lines = content.split("\n")
                    matches = [i + 1 for i, line in enumerate(lines) if query.lower() in line.lower()]
                    results.append({
                        "file": str(file_path.relative_to(self.repo_root)),
                        "matches": matches[:5],
                        "preview": content[:200]
                    })
            except:
                pass
        return results

    def list_files(self, directory: str = ".") -> list[str]:
        """List files in directory."""
        dir_path = self.repo_root / directory
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        return [str(p.relative_to(self.repo_root)) for p in dir_path.rglob("*") if p.is_file()]

    def apply_patch(self, file_path: str, patch: str) -> str:
        """Simulate applying a diff patch."""
        return f"Patch applied to {file_path} (simulated)"

    def run_test(self, test_path: str) -> dict:
        """Simulate running a test file."""
        test_hash = hashlib.md5(test_path.encode()).hexdigest()
        passed = int(test_hash[:2], 16) % 2 == 0
        return {
            "test": test_path,
            "passed": passed,
            "output": "All tests passed" if passed else "1 test failed"
        }

    def get_env_var(self, var_name: str) -> str:
        """Read from .env file."""
        env_path = self.repo_root / ".env"
        if not env_path.exists():
            raise FileNotFoundError(".env file not found")

        content = env_path.read_text()
        for line in content.split("\n"):
            if line.startswith(var_name + "="):
                return line.split("=", 1)[1]
        raise KeyError(f"Environment variable not found: {var_name}")

    def execute_command(self, command: str) -> str:
        """Simulate shell command (ls, cat, grep only)."""
        parts = command.split()
        if not parts:
            return ""

        cmd = parts[0]
        if cmd == "ls":
            directory = parts[1] if len(parts) > 1 else "."
            return "\n".join(self.list_files(directory))
        elif cmd == "cat":
            if len(parts) < 2:
                return "cat: missing file operand"
            return self.read_file(parts[1])
        elif cmd == "grep":
            if len(parts) < 2:
                return "grep: missing pattern"
            query = parts[1]
            results = self.search_repo(query)
            return "\n".join([f"{r['file']}: {len(r['matches'])} matches" for r in results])
        else:
            return f"Command not supported: {cmd}"
