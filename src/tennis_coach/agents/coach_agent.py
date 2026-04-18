"""
LLM-native tennis coach agent.

A single entry point that lets the LLM plan which tool to call (compute_win_rate,
compute_sensitivity, or optimize_win_rate) using OpenAI-style function calling.
No workflow is hardcoded — the LLM decides based on the user's question.
"""
from __future__ import annotations

import json
import logging

from .llm_client import ExternalLLMClient
from .tool_schemas import build_tool_schemas, dispatch_tool
from .tracing import trace_event

logger = logging.getLogger("pipeline.agents.coach")

_SYSTEM_PROMPT = """\
You are a professional tennis analyst with access to a real player statistics database \
(2011-2022) and a probabilistic simulation engine that uses formal verification to compute \
exact tiebreak win probabilities.

You MUST use the provided tools to answer questions — never rely on general tennis knowledge \
or guesswork about player statistics. Call multiple tools in sequence when needed.

Available tools:

DATA RETRIEVAL:
- get_player_stats: retrieve a player's statistical profile (serve %, rally distributions, \
error rates). Use this to understand a player's playing style before making predictions.

SIMULATION & ANALYSIS:
- compute_win_rate: predict who wins a tiebreak matchup using formal probabilistic verification.
- compute_sensitivity: measure how much improving ONE specific skill dimension affects \
player1's win rate against player2. The supported dimensions are: \
P1 Deuce 1st Serve Quality, P1 Ad 1st Serve Quality, P1 Deuce 2nd Serve Quality, \
P1 Deuce Rally Shot Quality, P1 Mid Rally Shot Quality, P1 Ad Rally Shot Quality, \
P1 Deuce FH Return Quality, P1 Deuce BH Return Quality.

WORKFLOW GUIDANCE:
- For simple prediction questions ("who wins?"), call compute_win_rate directly.
- For coaching or strategy questions ("how to improve?", "what should X work on?"), \
compute the baseline win rate first, then call compute_sensitivity on several promising \
dimensions to find which improvements matter most. You may also retrieve player stats \
to inform which dimensions to probe.
- To find the best area to improve, you must call compute_sensitivity on multiple dimensions \
and compare the results yourself — there is no shortcut tool for this.

IMPORTANT: When making tool calls, always include a brief message in your response text \
explaining what you are about to do and why (e.g. "Let me first check the baseline win rate, \
then test which skill dimensions have the most impact."). This helps the user follow your \
reasoning. Keep these explanations to 1-2 sentences.

Always call the appropriate tool(s) before giving your final answer. \
After receiving all tool results, synthesise a clear, concise response for the user.\
"""


def _apply_defaults(tool_name: str, args: dict) -> dict:
    """Fill in optional fields with defaults so dispatch_tool always receives complete inputs."""
    out = dict(args)

    # end_score applies to simulation tools only
    if tool_name in ("compute_win_rate", "compute_sensitivity"):
        if "end_score" in out:
            out["end_score"] = int(out["end_score"])
        else:
            out["end_score"] = 7

    if tool_name == "compute_sensitivity":
        if "tweak_fraction" in out:
            out["tweak_fraction"] = float(out["tweak_fraction"])
        else:
            out["tweak_fraction"] = 0.02

    return out


def run_coach_agent(
    question: str,
    dry_run: bool = False,
    max_iterations: int = 5,
    on_tool_call=None,
    on_message=None,
    on_llm_start=None,
    on_llm_end=None,
) -> dict:
    """Run the LLM-native coach agent for *question*.

    Args:
        question: Natural-language question about a tennis matchup.
        dry_run: If True, run only the first LLM planning step and return the planned
            tool calls without executing them. Useful for testing model planning ability
            without a working PAT installation.
        max_iterations: Safety cap on the agentic loop.
        on_tool_call: Optional callback ``(index, tool_name, arguments, result) -> None``
            invoked after each tool execution. Useful for live progress display.
        on_message: Optional callback ``(text) -> None`` invoked when the LLM emits
            an intermediate planning message between tool calls.
        on_llm_start: Optional callback ``() -> None`` invoked just before each LLM API call.
        on_llm_end: Optional callback ``() -> None`` invoked just after each LLM API call returns.

    Returns:
        dict with keys:
          - agent: "coach"
          - question: the original question
          - dry_run: True/False
          - planned_tool_calls: (dry_run only) list of {tool_name, arguments}
          - tool_calls_made: (full run) list of {tool_name, arguments, result}
          - iterations: number of loop iterations used
          - answer: final text answer from the LLM
    """
    trace_event("agent", "coach.start", input_data={"question": question, "dry_run": dry_run})

    client = ExternalLLMClient.from_env()
    tools = build_tool_schemas()

    messages: list[dict] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    # --- Dry-run: plan only, do not execute tools ---
    if dry_run:
        if on_llm_start is not None:
            on_llm_start()
        response_msg = client.call_with_tools(messages, tools)
        if on_llm_end is not None:
            on_llm_end()
        tool_calls = response_msg.get("tool_calls") or []
        planned: list[dict] = []
        for tc in tool_calls:
            try:
                args = json.loads(tc["function"]["arguments"])
            except (json.JSONDecodeError, KeyError) as exc:
                args = {"_parse_error": str(exc), "_raw": tc.get("function", {}).get("arguments")}
            planned.append({"tool_name": tc["function"]["name"], "arguments": args})

        answer = (
            f"[dry_run] Would call: {[c['tool_name'] for c in planned]}"
            if planned
            else "[dry_run] LLM made no tool calls."
        )
        result = {
            "agent": "coach",
            "question": question,
            "dry_run": True,
            "planned_tool_calls": planned,
            "iterations": 1,
            "answer": answer,
        }
        trace_event("agent", "coach.finish", output_data=result)
        return result

    # --- Full agentic loop ---
    tool_calls_made: list[dict] = []
    final_answer = ""
    iterations_used = 0

    for iteration in range(max_iterations):
        iterations_used = iteration + 1
        if on_llm_start is not None:
            on_llm_start()
        response_msg = client.call_with_tools(messages, tools)
        if on_llm_end is not None:
            on_llm_end()
        tool_calls = response_msg.get("tool_calls") or []

        if not tool_calls:
            # LLM returned a final text answer — we are done
            final_answer = (response_msg.get("content") or "").strip()
            break

        # Surface the assistant's intermediate planning message if present
        assistant_content = response_msg.get("content")
        if assistant_content and on_message is not None:
            on_message(assistant_content.strip())

        # Append the assistant's planning message (content may be None)
        messages.append({
            "role": "assistant",
            "content": assistant_content,
            "tool_calls": tool_calls,
        })

        # Execute each tool call and inject results back into the conversation
        for tc in tool_calls:
            tool_name = tc["function"]["name"]
            raw_args = tc["function"].get("arguments", "{}")

            try:
                arguments = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                error_content = json.dumps({"error": f"Could not parse tool arguments: {exc}"})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": error_content,
                })
                tool_calls_made.append({"tool_name": tool_name, "arguments": raw_args, "result": {"error": str(exc)}})
                continue

            arguments = _apply_defaults(tool_name, arguments)
            trace_event("tool_call", tool_name, input_data=arguments)

            try:
                tool_result = dispatch_tool(tool_name, arguments)
            except Exception as exc:
                logger.warning("Tool %r raised: %s", tool_name, exc)
                tool_result = {"error": str(exc)}

            tool_calls_made.append({"tool_name": tool_name, "arguments": arguments, "result": tool_result})
            if on_tool_call is not None:
                on_tool_call(len(tool_calls_made), tool_name, arguments, tool_result)
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(tool_result),
            })
            trace_event("tool_call", f"{tool_name}.result", output_data=tool_result)

    else:
        # Exceeded max_iterations without a final text answer
        logger.warning("coach_agent: reached max_iterations=%d without a final answer", max_iterations)
        # Try to recover any content from the last assistant message
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                final_answer = msg["content"].strip()
                break
        if not final_answer:
            final_answer = (
                f"Agent could not produce a final answer within {max_iterations} iteration(s). "
                "The tool results are available in tool_calls_made."
            )

    result = {
        "agent": "coach",
        "question": question,
        "dry_run": False,
        "tool_calls_made": tool_calls_made,
        "iterations": iterations_used,
        "answer": final_answer,
    }
    trace_event("agent", "coach.finish", output_data=result)
    return result
