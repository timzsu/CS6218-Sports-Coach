import logging
import os

# Top-level controller: set True to always enable debug logs.
DEBUG_LOGGING_ENABLED = False


def _env_debug_enabled() -> bool:
    return os.getenv("PAT_PIPELINE_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}


def configure_logging(force_debug: bool | None = None) -> None:
    level_debug = DEBUG_LOGGING_ENABLED or _env_debug_enabled()
    if force_debug is not None:
        level_debug = bool(force_debug)

    root = logging.getLogger("pipeline")
    root.setLevel(logging.DEBUG if level_debug else logging.INFO)

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root.addHandler(handler)


def set_debug_logging(enabled: bool) -> None:
    configure_logging(force_debug=enabled)
