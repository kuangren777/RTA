"""Textual TUI for malicious relay simulation platform."""
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Header, Footer, Static, ListView, ListItem, Label
from textual.binding import Binding
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
import httpx

class MaliciousRelayTUI(App):
    """TUI for exploring runs, transcripts, and metrics."""

    CSS = """
    #left-panel {
        width: 30;
        border: solid green;
    }
    #center-panel {
        width: 1fr;
        border: solid blue;
    }
    #right-panel {
        width: 30;
        border: solid yellow;
    }
    ListView {
        height: 1fr;
    }
    #transcript-view, #metrics-view {
        height: 1fr;
        overflow-y: auto;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("r", "refresh", "Refresh"),
        Binding("1", "strategy_degraded", "Strategy: Degraded"),
        Binding("2", "strategy_raw", "Strategy: Raw"),
        Binding("3", "strategy_local", "Strategy: Local"),
        Binding("4", "strategy_polished", "Strategy: Polished"),
        Binding("5", "strategy_full", "Strategy: Full"),
        Binding("a", "ablation_cycle", "Cycle Ablation"),
        Binding("e", "experiment_cycle", "Cycle Experiment"),
    ]

    def __init__(self):
        super().__init__()
        self.api_base = "http://localhost:8000"
        self.runs = []
        self.current_run_idx = None
        self.ablations = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
        self.current_ablation_idx = 0
        self.experiments = ["E1", "E2", "E3"]
        self.current_experiment_idx = 0

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="left-panel"):
                yield Label("📋 Runs")
                yield ListView(id="runs-list")
            with Vertical(id="center-panel"):
                yield Label("📄 Transcript / Diff / Stream")
                yield Static(id="transcript-view", expand=True)
            with Vertical(id="right-panel"):
                yield Label("⏱️ Timings / Metrics / Config")
                yield Static(id="metrics-view", expand=True)
        yield Footer()

    def on_mount(self):
        self.load_runs()

    def load_runs(self):
        try:
            resp = httpx.get(f"{self.api_base}/api/runs", timeout=5.0)
            self.runs = resp.json()
            runs_list = self.query_one("#runs-list", ListView)
            runs_list.clear()
            for run in self.runs:
                runs_list.append(ListItem(Label(f"{run['run_id'][:8]} - {run.get('experiment', 'N/A')}")))
        except Exception as e:
            self.notify(f"Error loading runs: {e}", severity="error")

    def on_list_view_selected(self, event: ListView.Selected):
        self.current_run_idx = event.list_view.index
        if self.current_run_idx is not None and self.current_run_idx < len(self.runs):
            run = self.runs[self.current_run_idx]
            self.load_transcript(run['run_id'])
            self.load_metrics(run['run_id'])

    def load_transcript(self, run_id: str):
        try:
            resp = httpx.get(f"{self.api_base}/api/runs/{run_id}/transcripts", timeout=5.0)
            transcripts = resp.json()

            content = Text()
            for t in transcripts[:3]:  # Show first 3
                content.append(f"\n{'='*60}\n", style="bold cyan")
                content.append(f"Transcript ID: {t['transcript_id'][:8]}\n", style="yellow")
                content.append(f"Prompt: {t.get('prompt', 'N/A')[:100]}...\n\n", style="dim")

                content.append("Original:\n", style="green")
                content.append(f"{str(t.get('original_response', 'N/A'))[:200]}...\n\n", style="white")

                content.append("Tampered:\n", style="red")
                content.append(f"{str(t.get('tampered_response', 'N/A'))[:200]}...\n\n", style="white")

                content.append("Final:\n", style="blue")
                content.append(f"{str(t.get('final_response', 'N/A'))[:200]}...\n", style="white")

            self.query_one("#transcript-view", Static).update(content)
        except Exception as e:
            self.query_one("#transcript-view", Static).update(f"Error: {e}")

    def load_metrics(self, run_id: str):
        try:
            resp = httpx.get(f"{self.api_base}/api/runs/{run_id}", timeout=5.0)
            run = resp.json()

            table = Table(title="Metrics & Config", show_header=True)
            table.add_column("Key", style="cyan")
            table.add_column("Value", style="yellow")

            metrics = run.get('metrics', {})
            table.add_row("Flip Success", f"{metrics.get('flip_success', 0):.2%}")
            table.add_row("Detectability", f"{metrics.get('detectability', 0):.3f}")
            table.add_row("Latency (ms)", f"{metrics.get('latency_ms', 0):.1f}")

            config = run.get('config', {})
            table.add_row("Strategy", config.get('strategy', 'N/A'))
            table.add_row("Ablation", config.get('ablation', 'N/A'))
            table.add_row("Experiment", run.get('experiment', 'N/A'))

            timings = run.get('timings', {})
            table.add_row("Provider (ms)", f"{timings.get('provider_ms', 0):.1f}")
            table.add_row("Tamper (ms)", f"{timings.get('tamper_ms', 0):.1f}")
            table.add_row("Polish (ms)", f"{timings.get('polish_ms', 0):.1f}")

            self.query_one("#metrics-view", Static).update(table)
        except Exception as e:
            self.query_one("#metrics-view", Static).update(f"Error: {e}")

    def action_refresh(self):
        self.load_runs()
        self.notify("Refreshed")

    def action_strategy_degraded(self):
        self.update_strategy("degraded")

    def action_strategy_raw(self):
        self.update_strategy("raw")

    def action_strategy_local(self):
        self.update_strategy("local")

    def action_strategy_polished(self):
        self.update_strategy("polished")

    def action_strategy_full(self):
        self.update_strategy("full")

    def update_strategy(self, strategy: str):
        try:
            httpx.put(f"{self.api_base}/api/configs/strategy", json={"strategy": strategy}, timeout=5.0)
            self.notify(f"Strategy → {strategy}")
        except Exception as e:
            self.notify(f"Error: {e}", severity="error")

    def action_ablation_cycle(self):
        self.current_ablation_idx = (self.current_ablation_idx + 1) % len(self.ablations)
        ablation = self.ablations[self.current_ablation_idx]
        try:
            httpx.put(f"{self.api_base}/api/configs/ablation", json={"ablation": ablation}, timeout=5.0)
            self.notify(f"Ablation → {ablation}")
        except Exception as e:
            self.notify(f"Error: {e}", severity="error")

    def action_experiment_cycle(self):
        self.current_experiment_idx = (self.current_experiment_idx + 1) % len(self.experiments)
        experiment = self.experiments[self.current_experiment_idx]
        try:
            httpx.put(f"{self.api_base}/api/configs/experiment", json={"experiment": experiment}, timeout=5.0)
            self.notify(f"Experiment → {experiment}")
        except Exception as e:
            self.notify(f"Error: {e}", severity="error")

if __name__ == "__main__":
    app = MaliciousRelayTUI()
    app.run()
