"""
OpenAI function-calling schemas for the three tennis coach tools,
plus a dispatch registry that maps tool names to their pipeline callables.
"""
from __future__ import annotations

import json
import logging

logger = logging.getLogger("pipeline.agents.tool_schemas")


def _load_dimensions() -> list[dict]:
    """Return [{name, description}] for all supported sensitivity dimensions."""
    from tennis_coach.pipeline.sensitivity import list_dimensions_with_descriptions
    return list_dimensions_with_descriptions()


def build_tool_schemas() -> list[dict]:
    """Build and return the list of OpenAI-format tool dicts.

    Called once per agent run so dimension loading is lazy (reads a JSON file).
    """
    dims = _load_dimensions()
    dim_names = [d["name"] for d in dims]
    dim_desc_block = "\n".join(f'  "{d["name"]}": {d["description"]}' for d in dims)

    return [
        {
            "type": "function",
            "function": {
                "name": "compute_win_rate",
                "description": (
                    "Predict the win probability for player1 against player2 in a tennis tiebreak "
                    "using formal probabilistic verification. "
                    "Use this tool when the user asks who would win a matchup, wants a head-to-head "
                    "prediction, or wants to know the win probability between two players."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "player1_name": {
                            "type": "string",
                            "description": "Full or partial last name of the first player (e.g. 'Sinner', 'Djokovic').",
                        },
                        "player2_name": {
                            "type": "string",
                            "description": "Full or partial last name of the second player.",
                        },
                        "end_score": {
                            "type": "integer",
                            "description": (
                                "Tiebreak target score — first player to reach this many points wins. "
                                "Default is 7 (standard tiebreak). Extract from the question if specified "
                                "(e.g. 'first to 10' → 10)."
                            ),
                        },
                    },
                    "required": ["player1_name", "player2_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compute_sensitivity",
                "description": (
                    "Measure how much improving ONE specific skill dimension (e.g. deuce-side first serve quality, "
                    "mid-rally shot quality) would change player1's win rate against player2. "
                    "Use this tool when the user asks about the impact of a single named skill area, "
                    "or wants to know how much a particular dimension matters."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "player1_name": {
                            "type": "string",
                            "description": "Full or partial last name of the first player.",
                        },
                        "player2_name": {
                            "type": "string",
                            "description": "Full or partial last name of the second player.",
                        },
                        "dimension": {
                            "type": "string",
                            "enum": dim_names,
                            "description": (
                                "The skill dimension to analyse. Must be exactly one of the supported values.\n"
                                f"Supported dimensions and what they represent:\n{dim_desc_block}"
                            ),
                        },
                        "tweak_fraction": {
                            "type": "number",
                            "description": (
                                "Fractional improvement to test, e.g. 0.05 means a 5% shift. "
                                "Extract from the question when the user specifies a percentage "
                                "(e.g. '5%' → 0.05). Default is 0.02."
                            ),
                        },
                        "end_score": {
                            "type": "integer",
                            "description": "Tiebreak target score. Default is 7.",
                        },
                    },
                    "required": ["player1_name", "player2_name", "dimension"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_player_stats",
                "description": (
                    "Retrieve a player's aggregated tennis statistics including serve percentages, "
                    "rally shot distributions, return patterns, and error rates. "
                    "Use this tool when you need to understand a player's playing style, strengths, "
                    "or weaknesses before running simulations."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "player_name": {
                            "type": "string",
                            "description": "Full or partial last name of the player (e.g. 'Sinner', 'Djokovic').",
                        },
                    },
                    "required": ["player_name"],
                },
            },
        },
    ]


def dispatch_tool(tool_name: str, arguments: dict) -> dict:
    """Execute the tool identified by *tool_name* with *arguments*.

    Arguments must already have defaults applied (see _apply_defaults in coach_agent).
    Raises ValueError for unknown tool names; propagates pipeline exceptions to the caller.
    """
    if tool_name == "compute_win_rate":
        from tennis_coach.pipeline.entrypoint import compute_win_rate_from_players
        return compute_win_rate_from_players(
            player1_name=arguments["player1_name"],
            player2_name=arguments["player2_name"],
            end_score=int(arguments.get("end_score", 7)),
        )

    if tool_name == "compute_sensitivity":
        from tennis_coach.pipeline.sensitivity import gradient_for_dimension_from_json
        payload = {
            "player1_name": arguments["player1_name"],
            "player2_name": arguments["player2_name"],
            "dimension": arguments["dimension"],
            "tweak_fraction": float(arguments.get("tweak_fraction", 0.02)),
            "end_score": int(arguments.get("end_score", 7)),
        }
        return gradient_for_dimension_from_json(payload)

    if tool_name == "get_player_stats":
        from tennis_coach.pipeline.data_retrieval import get_player_profile
        return get_player_profile(player_name=arguments["player_name"])

    raise ValueError(
        f"Unknown tool name {tool_name!r}. "
        f"Valid tools: compute_win_rate, compute_sensitivity, get_player_stats."
    )
