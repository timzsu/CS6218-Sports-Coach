"""
pat_runner.py — PAT Win-Rate Compute Utility (Project 5, CS6218)

Provides compute_win_rate(params) as an LLM-callable tool that:
  1. Fills a parametric PCSP template with shot probability weights
  2. Runs PAT3.Console.exe for probabilistic MDP verification
  3. Returns Player 1 win probability bounds and verification stats

Usage as LLM tool: pass a dict matching TOOL_SCHEMA["parameters"].
Usage as script:   python pat_runner.py  (runs a smoke test with all weights = 999)
"""

import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .logging_config import configure_logging

configure_logging()
logger = logging.getLogger("pipeline.pat_runner")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

from tennis_coach.paths import PAT_EXE, TEMPLATE_PCSP as MERGED_TEMPLATE

_SUPPORTED_HAND_COMBOS = {
    ("right", "left"): "RL",
    ("left", "right"): "LR",
    ("left", "left"): "LL",
    ("right", "right"): "RR",
}

# ---------------------------------------------------------------------------
# Valid shot names per player handedness and stroke position
# Used for param validation before invoking PAT
# ---------------------------------------------------------------------------

_STROKE_SHOTS = {
    "right": {
        "de": ["FH_Crosscourt", "FH_Downline", "FH_DownMid", "BH_InsideIn", "BH_InsideOut", "BH_DownMid", "Error"],
        "mid": ["FH_InsideOut", "FH_Crosscourt", "FH_DownMid", "BH_InsideOut", "BH_DownMid", "BH_Crosscourt", "Error"],
        "ad": ["BH_Crosscourt", "BH_Downline", "BH_DownMid", "FH_InsideOut", "FH_InsideIn", "FH_DownMid", "Error"],
    },
    "left": {
        "de": ["BH_Crosscourt", "BH_Downline", "BH_DownMid", "FH_InsideIn", "FH_InsideOut", "FH_DownMid", "Error"],
        "mid": ["BH_InsideOut", "BH_Crosscourt", "BH_DownMid", "FH_InsideOut", "FH_DownMid", "FH_Crosscourt", "Error"],
        "ad": ["FH_Crosscourt", "FH_Downline", "FH_DownMid", "BH_InsideOut", "BH_InsideIn", "BH_DownMid", "Error"],
    },
}

# Return shot names per (player_handedness, process, branch)
# branch: "de" = deuce-serve branch, "ad" = ad-serve branch
_RETURN_SHOTS = {
    "right": {
        "bh_de": ["BH_CrossCourt_DE", "BH_InsideIn", "BH_InsideOut", "BH_DownMid_DE", "BH_Error_DE"],
        "bh_ad": ["BH_CrossCourt_AD", "BH_DownLine", "BH_DownMid_AD", "BH_Error_AD"],
        "fh_de": ["FH_CrossCourt_DE", "FH_DownLine", "FH_DownMid_DE", "FH_Error_DE"],
        "fh_ad": ["FH_InsideOut", "FH_CrossCourt_AD", "FH_InsideIn", "FH_DownMid_AD", "FH_Error_AD"],
    },
    "left": {
        "bh_de": ["BH_CrossCourt_DE", "BH_DownLine", "BH_DownMid_DE", "BH_Error_DE"],
        "bh_ad": ["BH_InsideOut", "BH_CrossCourt_AD", "BH_InsideIn", "BH_DownMid_AD", "BH_Error_AD"],
        "fh_de": ["FH_CrossCourt_DE", "FH_InsideIn", "FH_InsideOut", "FH_DownMid_DE", "FH_Error_DE"],
        "fh_ad": ["FH_CrossCourt_AD", "FH_DownLine", "FH_DownMid_AD", "FH_Error_AD"],
    },
}

# ---------------------------------------------------------------------------
# Placeholder map builder
# Maps "{{PLACEHOLDER}}" → tuple of keys to navigate into params dict
# ---------------------------------------------------------------------------

def _build_placeholder_map(p1_hand: str, p2_hand: str) -> dict:
    """Return the full placeholder → param-path map for the given combo."""

    m = {
        # Metadata
        "{{MATCH_NAME}}":   ("match_name",),
        "{{PLAYER1_NAME}}": ("player1_name",),
        "{{PLAYER2_NAME}}": ("player2_name",),
        "{{END_SCORE}}":    ("end_score",),
    }

    # Helper: expand a serve process's 4 shots
    def add_serve(prefix, param_key):
        for shot in ("ServeT_in", "ServeWide_in", "ServeBody_in", "Serve_err"):
            m[f"{{{{{prefix}__{shot}}}}}"] = (param_key, shot)

    add_serve("P1_SERVE_DE",  "player1_serve_deuce")
    add_serve("P1_SERVE_DE2", "player1_serve_deuce_2nd")
    add_serve("P1_SERVE_AD",  "player1_serve_ad")
    add_serve("P1_SERVE_AD2", "player1_serve_ad_2nd")
    add_serve("P2_SERVE_DE",  "player2_serve_deuce")
    add_serve("P2_SERVE_DE2", "player2_serve_deuce_2nd")
    add_serve("P2_SERVE_AD",  "player2_serve_ad")
    add_serve("P2_SERVE_AD2", "player2_serve_ad_2nd")

    # Helper: expand stroke shots for a given player/position
    def add_stroke(prefix, param_key, hand, pos):
        for shot in _STROKE_SHOTS[hand][pos]:
            m[f"{{{{{prefix}__{shot}}}}}"] = (param_key, shot)

    add_stroke("P1_STROKE_DE",  "player1_stroke_deuce", p1_hand, "de")
    add_stroke("P1_STROKE_MID", "player1_stroke_mid",   p1_hand, "mid")
    add_stroke("P1_STROKE_AD",  "player1_stroke_ad",    p1_hand, "ad")
    add_stroke("P2_STROKE_DE",  "player2_stroke_deuce", p2_hand, "de")
    add_stroke("P2_STROKE_MID", "player2_stroke_mid",   p2_hand, "mid")
    add_stroke("P2_STROKE_AD",  "player2_stroke_ad",    p2_hand, "ad")

    # Helper: expand return shots
    def add_return(prefix, param_key, hand, proc):
        for shot in _RETURN_SHOTS[hand][proc]:
            m[f"{{{{{prefix}__{shot}}}}}"] = (param_key, shot)

    # P2 returns depend on P2's handedness
    add_return("P2_RET_BH_DE", "player2_return_backhand_deuce", p2_hand, "bh_de")
    add_return("P2_RET_BH_AD", "player2_return_backhand_ad",    p2_hand, "bh_ad")
    add_return("P2_RET_FH_DE", "player2_return_forehand_deuce", p2_hand, "fh_de")
    add_return("P2_RET_FH_AD", "player2_return_forehand_ad",    p2_hand, "fh_ad")

    # P1 returns depend on P1's handedness
    add_return("P1_RET_BH_DE", "player1_return_backhand_deuce", p1_hand, "bh_de")
    add_return("P1_RET_BH_AD", "player1_return_backhand_ad",    p1_hand, "bh_ad")
    add_return("P1_RET_FH_DE", "player1_return_forehand_deuce", p1_hand, "fh_de")
    add_return("P1_RET_FH_AD", "player1_return_forehand_ad",    p1_hand, "fh_ad")

    return m


# ---------------------------------------------------------------------------
# JSON Schema (importable by callers as TOOL_SCHEMA)
# ---------------------------------------------------------------------------

TOOL_SCHEMA = {
    "name": "compute_win_rate",
    "description": (
        "Compute Player 1 win probability in a tennis tiebreak using PAT formal "
        "verification (probabilistic MDP model checking). "
        "Provide shot probability weights as positive integers; PAT normalises "
        "them internally so only relative magnitudes matter. "
        "Valid stroke shot names depend on the player's handedness:\n"
        "  Right-handed at deuce pos: FH_Crosscourt FH_Downline FH_DownMid "
        "BH_InsideIn BH_InsideOut BH_DownMid Error\n"
        "  Left-handed at deuce pos:  BH_Crosscourt BH_Downline BH_DownMid "
        "FH_InsideIn FH_InsideOut FH_DownMid Error\n"
        "  Mid pos (all): FH_InsideOut FH_Crosscourt FH_DownMid "
        "BH_InsideOut BH_DownMid BH_Crosscourt Error  (right-handed order; "
        "left-handed swaps BH/FH prefixes)\n"
        "Supported handedness combos: right/left (RL), left/right (LR), "
        "left/left (LL), right/right (RR)."
    ),
    "parameters": {
        "type": "object",
        "required": [
            "player1_handedness", "player2_handedness",
            "player1_serve_deuce",     "player1_serve_deuce_2nd",
            "player1_serve_ad",        "player1_serve_ad_2nd",
            "player2_stroke_deuce",    "player2_stroke_mid",   "player2_stroke_ad",
            "player2_return_backhand_deuce", "player2_return_backhand_ad",
            "player2_return_forehand_deuce", "player2_return_forehand_ad",
            "player2_serve_deuce",     "player2_serve_deuce_2nd",
            "player2_serve_ad",        "player2_serve_ad_2nd",
            "player1_stroke_deuce",    "player1_stroke_mid",   "player1_stroke_ad",
            "player1_return_backhand_deuce", "player1_return_backhand_ad",
            "player1_return_forehand_deuce", "player1_return_forehand_ad",
        ],
        "properties": {
            "player1_handedness": {
                "type": "string", "enum": ["right", "left"],
                "description": "Player 1 dominant hand."
            },
            "player2_handedness": {
                "type": "string", "enum": ["right", "left"],
                "description": "Player 2 dominant hand."
            },
            "match_name":   {"type": "string",  "default": "Tiebreak"},
            "player1_name": {"type": "string",  "default": "Player1"},
            "player2_name": {"type": "string",  "default": "Player2"},
            "end_score":    {"type": "integer", "minimum": 2, "default": 7,
                             "description": "Points needed to win (7 for standard tiebreak)."},
            # --- Serves (same structure for all combos) ---
            "player1_serve_deuce": {
                "type": "object",
                "description": "P1 1st serve weights from deuce court. Keys: ServeT_in, ServeWide_in, ServeBody_in, Serve_err."
            },
            "player1_serve_deuce_2nd": {
                "type": "object",
                "description": "P1 2nd serve from deuce court (Serve_err = double fault)."
            },
            "player1_serve_ad": {
                "type": "object",
                "description": "P1 1st serve weights from ad court. Keys: ServeT_in, ServeWide_in, ServeBody_in, Serve_err."
            },
            "player1_serve_ad_2nd": {
                "type": "object",
                "description": "P1 2nd serve from ad court (Serve_err = double fault)."
            },
            "player2_serve_deuce": {
                "type": "object",
                "description": "P2 1st serve weights from deuce court. Keys: ServeT_in, ServeWide_in, ServeBody_in, Serve_err."
            },
            "player2_serve_deuce_2nd": {
                "type": "object",
                "description": "P2 2nd serve from deuce court (Serve_err = double fault)."
            },
            "player2_serve_ad": {
                "type": "object",
                "description": "P2 1st serve weights from ad court."
            },
            "player2_serve_ad_2nd": {
                "type": "object",
                "description": "P2 2nd serve from ad court (Serve_err = double fault)."
            },
            # --- Rally strokes (shot key names depend on player handedness) ---
            "player1_stroke_deuce": {
                "type": "object",
                "description": "P1 rally weights from deuce-side (pos 1). Shot keys depend on player1_handedness."
            },
            "player1_stroke_mid": {
                "type": "object",
                "description": "P1 rally weights from middle (pos 2)."
            },
            "player1_stroke_ad": {
                "type": "object",
                "description": "P1 rally weights from ad-side (pos 3)."
            },
            "player2_stroke_deuce": {
                "type": "object",
                "description": "P2 rally weights from deuce-side (pos 6). Shot keys depend on player2_handedness."
            },
            "player2_stroke_mid": {
                "type": "object",
                "description": "P2 rally weights from middle (pos 5)."
            },
            "player2_stroke_ad": {
                "type": "object",
                "description": "P2 rally weights from ad-side (pos 4)."
            },
            # --- Returns ---
            "player2_return_backhand_deuce": {
                "type": "object",
                "description": (
                    "P2 BH return weights when P1 serves from deuce court. "
                    "Right P2 keys: BH_InsideOut BH_CrossCourt_DE BH_InsideIn BH_DownMid_DE BH_Error_DE. "
                    "Left P2 keys: BH_CrossCourt_DE BH_DownLine BH_DownMid_DE BH_Error_DE."
                )
            },
            "player2_return_backhand_ad": {
                "type": "object",
                "description": (
                    "P2 BH return weights when P1 serves from ad court. "
                    "Right P2 keys: BH_CrossCourt_AD BH_DownLine BH_DownMid_AD BH_Error_AD. "
                    "Left P2 keys: BH_InsideIn BH_CrossCourt_AD BH_InsideOut BH_DownMid_AD BH_Error_AD."
                )
            },
            "player2_return_forehand_deuce": {
                "type": "object",
                "description": (
                    "P2 FH return weights when P1 serves from deuce court. "
                    "Right P2 keys: FH_CrossCourt_DE FH_DownLine FH_DownMid_DE FH_Error_DE. "
                    "Left P2 keys: FH_InsideOut FH_CrossCourt_DE FH_InsideIn FH_DownMid_DE FH_Error_DE."
                )
            },
            "player2_return_forehand_ad": {
                "type": "object",
                "description": (
                    "P2 FH return weights when P1 serves from ad court. "
                    "Right P2 keys: FH_InsideIn FH_CrossCourt_AD FH_InsideOut FH_DownMid_AD FH_Error_AD. "
                    "Left P2 keys: FH_CrossCourt_AD FH_DownLine FH_DownMid_AD FH_Error_AD."
                )
            },
            "player1_return_backhand_deuce": {
                "type": "object",
                "description": (
                    "P1 BH return weights when P2 serves from deuce court. "
                    "Right P1 keys: BH_CrossCourt_DE BH_InsideIn BH_InsideOut BH_DownMid_DE BH_Error_DE. "
                    "Left P1 keys: BH_CrossCourt_DE BH_DownLine BH_DownMid_DE BH_Error_DE."
                )
            },
            "player1_return_backhand_ad": {
                "type": "object",
                "description": (
                    "P1 BH return weights when P2 serves from ad court. "
                    "Right P1 keys: BH_CrossCourt_AD BH_DownLine BH_DownMid_AD BH_Error_AD. "
                    "Left P1 keys: BH_InsideOut BH_CrossCourt_AD BH_InsideIn BH_DownMid_AD BH_Error_AD."
                )
            },
            "player1_return_forehand_deuce": {
                "type": "object",
                "description": (
                    "P1 FH return weights when P2 serves from deuce court. "
                    "Right P1 keys: FH_CrossCourt_DE FH_DownLine FH_DownMid_DE FH_Error_DE. "
                    "Left P1 keys: FH_CrossCourt_DE FH_InsideIn FH_InsideOut FH_DownMid_DE FH_Error_DE."
                )
            },
            "player1_return_forehand_ad": {
                "type": "object",
                "description": (
                    "P1 FH return weights when P2 serves from ad court. "
                    "Right P1 keys: FH_InsideOut FH_CrossCourt_AD FH_InsideIn FH_DownMid_AD FH_Error_AD. "
                    "Left P1 keys: FH_CrossCourt_AD FH_DownLine FH_DownMid_AD FH_Error_AD."
                )
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_params(params: dict) -> None:
    """Raise ValueError with a descriptive message if params are invalid."""
    p1 = params.get("player1_handedness")
    p2 = params.get("player2_handedness")
    logger.debug("validate_params: p1_handedness=%r p2_handedness=%r", p1, p2)

    if (p1, p2) not in _SUPPORTED_HAND_COMBOS:
        supported = ", ".join(f"({a}/{b})" for a, b in sorted(_SUPPORTED_HAND_COMBOS))
        raise ValueError(
            f"Unsupported handedness combo player1={p1!r} player2={p2!r}. "
            f"Supported: {supported}."
        )

    # Validate stroke shot keys
    stroke_checks = [
        ("player1_stroke_deuce", p1, "de"),
        ("player1_stroke_mid",   p1, "mid"),
        ("player1_stroke_ad",    p1, "ad"),
        ("player2_stroke_deuce", p2, "de"),
        ("player2_stroke_mid",   p2, "mid"),
        ("player2_stroke_ad",    p2, "ad"),
    ]
    for param_key, hand, pos in stroke_checks:
        provided = set(params.get(param_key, {}).keys())
        expected = set(_STROKE_SHOTS[hand][pos])
        if provided != expected:
            extra   = provided - expected
            missing = expected - provided
            msg_parts = []
            if missing:
                msg_parts.append(f"missing keys: {sorted(missing)}")
            if extra:
                msg_parts.append(f"unexpected keys: {sorted(extra)}")
            raise ValueError(
                f"Parameter '{param_key}' for {hand}-handed player has "
                + " and ".join(msg_parts) + "."
            )

    # Validate return shot keys
    return_checks = [
        ("player2_return_backhand_deuce", p2, "bh_de"),
        ("player2_return_backhand_ad",    p2, "bh_ad"),
        ("player2_return_forehand_deuce", p2, "fh_de"),
        ("player2_return_forehand_ad",    p2, "fh_ad"),
        ("player1_return_backhand_deuce", p1, "bh_de"),
        ("player1_return_backhand_ad",    p1, "bh_ad"),
        ("player1_return_forehand_deuce", p1, "fh_de"),
        ("player1_return_forehand_ad",    p1, "fh_ad"),
    ]
    for param_key, hand, proc in return_checks:
        provided = set(params.get(param_key, {}).keys())
        expected = set(_RETURN_SHOTS[hand][proc])
        if provided != expected:
            extra   = provided - expected
            missing = expected - provided
            msg_parts = []
            if missing:
                msg_parts.append(f"missing keys: {sorted(missing)}")
            if extra:
                msg_parts.append(f"unexpected keys: {sorted(extra)}")
            raise ValueError(
                f"Parameter '{param_key}' for {hand}-handed player has "
                + " and ".join(msg_parts) + "."
            )


# ---------------------------------------------------------------------------
# Template filling
# ---------------------------------------------------------------------------

_METADATA_DEFAULTS = {
    "match_name":   "Tiebreak",
    "player1_name": "Player1",
    "player2_name": "Player2",
    "end_score":    7,
}


def fill_template(template_text: str, params: dict) -> str:
    """
    Substitute all {{PLACEHOLDER}} markers in template_text using params.

    Returns the filled PCSP text. Raises ValueError if any markers remain
    after substitution (signals missing required parameter).
    """
    # Apply metadata defaults for optional keys
    full_params = dict(params)
    for key, default in _METADATA_DEFAULTS.items():
        full_params.setdefault(key, default)

    p1_hand = full_params["player1_handedness"]
    p2_hand = full_params["player2_handedness"]
    combo_key = _SUPPORTED_HAND_COMBOS[(p1_hand, p2_hand)]
    logger.debug("fill_template: combo_key=%s", combo_key)

    begin_marker = f"%%BEGIN:{combo_key}"
    end_marker = f"%%END:{combo_key}"
    begin_index = template_text.find(begin_marker)
    if begin_index < 0:
        raise ValueError(
            f"Could not find merged template section '{combo_key}' in {MERGED_TEMPLATE}."
        )

    block_start = template_text.find("\n", begin_index)
    if block_start < 0:
        raise ValueError(f"Malformed merged template section '{combo_key}' in {MERGED_TEMPLATE}.")

    end_index = template_text.find(end_marker, block_start + 1)
    if end_index < 0:
        raise ValueError(
            f"Could not find merged template closing marker for '{combo_key}' in {MERGED_TEMPLATE}."
        )

    core_template_text = template_text[block_start + 1:end_index].strip()

    text = core_template_text
    placeholder_map = _build_placeholder_map(p1_hand, p2_hand)
    logger.debug("fill_template: applying %d placeholders", len(placeholder_map))

    for placeholder, key_path in placeholder_map.items():
        # Navigate key_path into full_params
        node = full_params
        for key in key_path:
            node = node[key]
        text = text.replace(placeholder, str(node))

    # Check for unresolved markers
    remaining = re.findall(r"\{\{[^}]+\}\}", text)
    if remaining:
        raise ValueError(
            f"Unresolved template placeholders after substitution: "
            f"{sorted(set(remaining))}. Check that all required parameters "
            f"are present in the input."
        )

    return text


# ---------------------------------------------------------------------------
# PAT console runner
# ---------------------------------------------------------------------------

def run_pat_console(pcsp_content: str, persist_pcsp_path: Path | None = None) -> str:
    """
    Write pcsp_content to a temp file, invoke PAT3.Console.exe, and return
    the raw output text.

    Raises RuntimeError on non-zero PAT exit code.
    Cleans up both temp files in a finally block.
    """
    if not PAT_EXE.exists():
        raise FileNotFoundError(
            f"PAT executable not found at {PAT_EXE}. "
            "Check that the tools/PAT351 directory is present."
        )

    pcsp_path = None
    out_path = None
    cleanup_temp_files = persist_pcsp_path is None
    logger.debug("run_pat_console: persist_pcsp_path=%s", persist_pcsp_path)
    try:
        if persist_pcsp_path is None:
            # Write PCSP to a named temp file (must be closed before PAT opens it)
            fd, pcsp_path = tempfile.mkstemp(suffix=".pcsp")
            os.close(fd)
            Path(pcsp_path).write_text(pcsp_content, encoding="utf-8")
        else:
            persist_pcsp_path.parent.mkdir(parents=True, exist_ok=True)
            persist_pcsp_path.write_text(pcsp_content, encoding="utf-8")
            pcsp_path = str(persist_pcsp_path)

        out_path = pcsp_path.replace(".pcsp", ".out.txt")

        result = subprocess.run(
            [str(PAT_EXE), "-pcsp", pcsp_path, out_path],
            capture_output=True,
            text=True,
            timeout=120,
        )
        logger.debug("run_pat_console: PAT returncode=%s out_path=%s", result.returncode, out_path)

        if result.returncode != 0:
            raise RuntimeError(
                f"PAT3.Console.exe exited with code {result.returncode}.\n"
                f"stderr: {result.stderr}\nstdout: {result.stdout}"
            )

        return Path(out_path).read_text(encoding="utf-8", errors="replace")

    finally:
        if cleanup_temp_files:
            for path in (pcsp_path, out_path):
                if path and os.path.exists(path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass


# ---------------------------------------------------------------------------
# Output parser
# ---------------------------------------------------------------------------

def parse_pat_output(output_text: str) -> dict:
    """
    Parse the raw PAT output text and return a structured result dict.

    Keys returned:
        assertion_valid   bool
        prob_lower        float
        prob_upper        float
        visited_states    int
        total_transitions int
        mdp_iterations    int
        time_used_s       float
        memory_used_kb    float

    Raises ValueError if any expected field cannot be parsed.
    """
    patterns = {
        "assertion_valid":   (r"is (Valid|Invalid) with Probability",  None),
        "prob_lower":        (r"Probability \[(\d+\.\d+),",           float),
        "prob_upper":        (r",\s*(\d+\.\d+)\]",                    float),
        "visited_states":    (r"Visited States:(\d+)",                 int),
        "total_transitions": (r"Total Transitions:(\d+)",              int),
        "mdp_iterations":    (r"MDP Iterations:(\d+)",                 int),
        "time_used_s":       (r"Time Used:([\d.]+)s",                  float),
        "memory_used_kb":    (r"Estimated Memory Used:([\d.]+)KB",     float),
    }

    result = {}
    for field, (pattern, cast) in patterns.items():
        m = re.search(pattern, output_text)
        if m is None:
            raise ValueError(
                f"Could not parse field '{field}' from PAT output.\n"
                f"--- Raw output ---\n{output_text}"
            )
        if field == "assertion_valid":
            result[field] = m.group(1) == "Valid"
        else:
            result[field] = cast(m.group(1))

    logger.debug(
        "parse_pat_output: prob=[%.5f, %.5f] states=%d transitions=%d",
        result["prob_lower"],
        result["prob_upper"],
        result["visited_states"],
        result["total_transitions"],
    )

    return result


def compute_win_rate(params: dict, persist_pcsp_path: Path | None = None) -> dict:
    """
    Compute Player 1 win probability for a tennis tiebreak matchup.

    Parameters
    ----------
    params : dict
        Must match TOOL_SCHEMA["parameters"]. Required keys include
        player1_handedness, player2_handedness, and all shot probability
        dicts (serves, strokes, returns).

    Returns
    -------
    dict with keys:
        assertion_valid   bool   — True if PAT found a valid probability
        prob_lower        float  — lower bound of win probability interval
        prob_upper        float  — upper bound of win probability interval
        visited_states    int
        total_transitions int
        mdp_iterations    int
        time_used_s       float
        memory_used_kb    float
    """
    validate_params(params)
    logger.debug(
        "compute_win_rate: start match_name=%r player1=%r player2=%r",
        params.get("match_name"),
        params.get("player1_name"),
        params.get("player2_name"),
    )

    template_text = MERGED_TEMPLATE.read_text(encoding="utf-8")
    filled = fill_template(template_text, params)
    logger.debug("compute_win_rate: template filled, pcsp_length=%d", len(filled))
    raw_output = run_pat_console(filled, persist_pcsp_path=persist_pcsp_path)
    parsed = parse_pat_output(raw_output)
    logger.debug("compute_win_rate: complete")
    return parsed


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def _make_equal_weights(shots: list, weight: int = 999) -> dict:
    return {s: weight for s in shots}


if __name__ == "__main__":
    print("Running smoke test: RL model, all weights = 999")
    print(f"Expected result: prob_lower ≈ 0.47713, prob_upper ≈ 0.52287\n")

    p1, p2 = "right", "left"

    test_params = {
        "player1_handedness": p1,
        "player2_handedness": p2,
        "match_name":   "Smoke Test",
        "player1_name": "Federer",
        "player2_name": "Nadal",
        "end_score":    7,
        # P1 serves
        "player1_serve_deuce":     _make_equal_weights(["ServeT_in","ServeWide_in","ServeBody_in","Serve_err"]),
        "player1_serve_deuce_2nd": _make_equal_weights(["ServeT_in","ServeWide_in","ServeBody_in","Serve_err"]),
        "player1_serve_ad":        _make_equal_weights(["ServeT_in","ServeWide_in","ServeBody_in","Serve_err"]),
        "player1_serve_ad_2nd":    _make_equal_weights(["ServeT_in","ServeWide_in","ServeBody_in","Serve_err"]),
        # P2 serves
        "player2_serve_deuce":     _make_equal_weights(["ServeT_in","ServeWide_in","ServeBody_in","Serve_err"]),
        "player2_serve_deuce_2nd": _make_equal_weights(["ServeT_in","ServeWide_in","ServeBody_in","Serve_err"]),
        "player2_serve_ad":        _make_equal_weights(["ServeT_in","ServeWide_in","ServeBody_in","Serve_err"]),
        "player2_serve_ad_2nd":    _make_equal_weights(["ServeT_in","ServeWide_in","ServeBody_in","Serve_err"]),
        # P1 strokes (right-handed)
        "player1_stroke_deuce": _make_equal_weights(_STROKE_SHOTS[p1]["de"]),
        "player1_stroke_mid":   _make_equal_weights(_STROKE_SHOTS[p1]["mid"]),
        "player1_stroke_ad":    _make_equal_weights(_STROKE_SHOTS[p1]["ad"]),
        # P2 strokes (left-handed)
        "player2_stroke_deuce": _make_equal_weights(_STROKE_SHOTS[p2]["de"]),
        "player2_stroke_mid":   _make_equal_weights(_STROKE_SHOTS[p2]["mid"]),
        "player2_stroke_ad":    _make_equal_weights(_STROKE_SHOTS[p2]["ad"]),
        # P2 returns (left-handed)
        "player2_return_backhand_deuce": _make_equal_weights(_RETURN_SHOTS[p2]["bh_de"]),
        "player2_return_backhand_ad":    _make_equal_weights(_RETURN_SHOTS[p2]["bh_ad"]),
        "player2_return_forehand_deuce": _make_equal_weights(_RETURN_SHOTS[p2]["fh_de"]),
        "player2_return_forehand_ad":    _make_equal_weights(_RETURN_SHOTS[p2]["fh_ad"]),
        # P1 returns (right-handed)
        "player1_return_backhand_deuce": _make_equal_weights(_RETURN_SHOTS[p1]["bh_de"]),
        "player1_return_backhand_ad":    _make_equal_weights(_RETURN_SHOTS[p1]["bh_ad"]),
        "player1_return_forehand_deuce": _make_equal_weights(_RETURN_SHOTS[p1]["fh_de"]),
        "player1_return_forehand_ad":    _make_equal_weights(_RETURN_SHOTS[p1]["fh_ad"]),
    }

    result = compute_win_rate(test_params)
    print(json.dumps(result, indent=2))
