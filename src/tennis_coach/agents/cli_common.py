import json
import logging

from tennis_coach.pipeline.logging_config import set_debug_logging

from .tracing import configure_tracing, current_trace_file


logger = logging.getLogger("pipeline.agents.cli")


def setup_debug(enabled: bool, trace: bool = False, trace_file: str | None = None) -> None:
    set_debug_logging(enabled)
    configured_trace_file = configure_tracing(enabled=trace, trace_file=trace_file)
    if configured_trace_file:
        logger.info("Trace logging enabled: %s", configured_trace_file)


def add_trace_flags(parser) -> None:
    parser.add_argument("--trace", action="store_true", help="Enable JSONL trace for LLM/tool auditing")
    parser.add_argument("--trace-file", default="", help="Optional trace JSONL path (default: src/traces/auto)")


def emit_agent_output(output: dict) -> None:
    if output.get("trace_file") is None:
        active_trace_file = current_trace_file()
        if active_trace_file:
            output["trace_file"] = active_trace_file
    print(output["answer"])
    print(json.dumps(output, indent=2, ensure_ascii=False))
