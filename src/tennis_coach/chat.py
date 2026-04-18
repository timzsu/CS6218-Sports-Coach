"""
Interactive chat CLI for the tennis coach agent.

Usage
-----
    python src/chat.py
    python src/chat.py --max-iterations 10
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time

from rich.console import Console
from rich.markdown import Markdown

from tennis_coach.agents.coach_agent import run_coach_agent

console = Console(highlight=False)

# -- Thinking spinner -------------------------------------------------------

_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class ThinkingSpinner:
    """Animated spinner shown while the LLM is processing."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0

    def start(self) -> None:
        self._stop.clear()
        self._start_time = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        # Clear the spinner line
        sys.stderr.write("\r\033[K")
        sys.stderr.flush()

    def _run(self) -> None:
        i = 0
        while not self._stop.is_set():
            elapsed = time.monotonic() - self._start_time
            mins, secs = divmod(int(elapsed), 60)
            time_str = f"{mins}m {secs}s" if mins > 0 else f"{secs}s"
            frame = _SPINNER_FRAMES[i % len(_SPINNER_FRAMES)]
            sys.stderr.write(f"\r  {frame} Thinking ({time_str})")
            sys.stderr.flush()
            i += 1
            self._stop.wait(0.1)


spinner = ThinkingSpinner()


# -- Formatting helpers -----------------------------------------------------

_TOOL_DISPLAY = {
    "compute_win_rate": {
        "label": "PAT3 Win Rate Calculation",
        "format_input": lambda a: f"{a.get('player1_name', '?')} vs {a.get('player2_name', '?')}"
                                  + (f" (first to {a['end_score']})" if a.get("end_score", 7) != 7 else ""),
        "format_result": lambda r: f"{r.get('player1_name', '?')} win rate: {r.get('winning_percentage', '?')}%"
                                   f" [{r.get('prob_lower', 0)*100:.1f}% - {r.get('prob_upper', 0)*100:.1f}%]",
    },
    "compute_sensitivity": {
        "label": "PAT3 Sensitivity Analysis",
        "format_input": lambda a: (
            f"{a.get('player1_name', '?')} vs {a.get('player2_name', '?')}\n"
            f"      Dimension: {a.get('dimension', '?')}"
            + (f"\n      Tweak: {a['tweak_fraction']:.0%}" if a.get("tweak_fraction", 0.02) != 0.02 else "")
        ),
        "format_result": lambda r: f"+{r.get('expected_gain_percentage_points', '?')}pp win rate gain",
    },
    "get_player_stats": {
        "label": "Player Stats Retrieval",
        "format_input": lambda a: a.get("player_name", "?"),
        "format_result": lambda r: (
            f"{r.get('player_name', '?')} ({r.get('handedness', '?')}-handed)"
            f" | {r.get('total_events', '?')} events"
            f" | Rally error rate: {r.get('rally', {}).get('error_rate_pct', '?')}%"
        ),
    },
}


def _strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (Qwen3 internal reasoning)."""
    return re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()


def _on_llm_start() -> None:
    spinner.start()


def _on_llm_end() -> None:
    spinner.stop()


def _extract_plan(text: str) -> str:
    """Extract visible content, falling back to a summary from <think> blocks."""
    # First try: visible content outside <think> tags
    visible = re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()
    if visible:
        return visible

    # Fallback: extract the last paragraph from the <think> block
    # (Qwen3 puts all reasoning in <think>; the last paragraph is usually the plan)
    match = re.search(r"<think>([\s\S]*?)</think>", text)
    if not match:
        return ""

    think_text = match.group(1).strip()
    paragraphs = [p.strip() for p in think_text.split("\n\n") if p.strip()]
    if not paragraphs:
        return ""

    summary = " ".join(paragraphs[-1].split())
    if len(summary) > 250:
        summary = summary[:247] + "..."
    return summary


def _on_message(text: str) -> None:
    """Print the LLM's intermediate planning message."""
    clean = _extract_plan(text)
    if clean:
        console.print(f"  [italic dim]{clean}[/italic dim]")
        console.print()


def _on_tool_call(index: int, tool_name: str, arguments: dict, result: dict) -> None:
    """Print a tool call as it happens."""
    info = _TOOL_DISPLAY.get(tool_name)

    if "error" in result:
        label = info["label"] if info else tool_name
        console.print(f"  [dim]\\[{index}][/dim] [bold]{label}[/bold]")
        console.print(f"      [red]Error: {result['error']}[/red]")
        console.print()
        return

    if info is None:
        console.print(f"  [dim]\\[{index}][/dim] [bold]{tool_name}[/bold]")
        console.print(f"      {json.dumps(result)[:120]}")
        console.print()
        return

    console.print(f"  [dim]\\[{index}][/dim] [bold]{info['label']}[/bold]")
    console.print(f"      {info['format_input'](arguments)}")
    console.print(f"      [green]=> {info['format_result'](result)}[/green]")
    console.print()


# -- Main loop --------------------------------------------------------------

def main() -> None:
    import argparse
    import logging

    parser = argparse.ArgumentParser(description="Tennis coach chat CLI.")
    parser.add_argument(
        "--max-iterations", type=int, default=10,
        help="Maximum agentic loop iterations per question (default: 10).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.ERROR)
    # Suppress pipeline/agent warnings — errors are already shown via tool call display
    logging.getLogger("pipeline").setLevel(logging.ERROR)

    console.print()
    console.print("[bold]Tennis Coach AI[/bold]")
    console.print("Ask a question about tennis matchups, strategy, or player stats.")
    console.print("Type [bold]quit[/bold] or [bold]exit[/bold] to leave.\n")

    while True:
        try:
            question = console.input("[bold cyan]> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break

        console.print()
        try:
            result = run_coach_agent(
                question=question,
                max_iterations=args.max_iterations,
                on_tool_call=_on_tool_call,
                on_message=_on_message,
                on_llm_start=_on_llm_start,
                on_llm_end=_on_llm_end,
            )
        except KeyboardInterrupt:
            spinner.stop()
            console.print("\n  [dim]Interrupted.[/dim]\n")
            continue
        except Exception as exc:
            spinner.stop()
            console.print(f"  [red]Error: {exc}[/red]\n")
            continue

        answer = _strip_think(result.get("answer", "(no answer)"))
        console.print()
        console.print(Markdown(answer))
        console.print()


if __name__ == "__main__":
    main()
