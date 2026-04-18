import logging

from pydantic import BaseModel, Field

from .data_retrieval import resolve_player_name
from .logging_config import configure_logging

configure_logging()
logger = logging.getLogger("pipeline.model_construction")


STROKE_SHOTS = {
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

RETURN_SHOTS = {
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


class MatchupInput(BaseModel):
    player1_name: str = Field(min_length=1)
    player2_name: str = Field(min_length=1)
    end_score: int = Field(default=7, ge=2)


def _weight_from_count(count: int) -> int:
    return max(1, int(count))


def _key_to_direction(shot_key: str) -> tuple[str, str]:
    wing = "forehand" if shot_key.startswith("FH_") else "backhand"
    if "InsideOut" in shot_key:
        return wing, "insideout"
    if "InsideIn" in shot_key:
        return wing, "insidein"
    if "Crosscourt" in shot_key or "CrossCourt" in shot_key:
        return wing, "crosscourt"
    if "Downline" in shot_key or "DownLine" in shot_key:
        return wing, "downline"
    if "DownMid" in shot_key:
        return wing, "downmid"
    return wing, "downmid"


def _build_stroke_weights(player_stats: dict, hand: str, pos: str) -> dict:
    out = {}
    for shot_key in STROKE_SHOTS[hand][pos]:
        if shot_key == "Error":
            out[shot_key] = _weight_from_count(player_stats["stroke"]["error"])
            continue
        wing, direction = _key_to_direction(shot_key)
        out[shot_key] = _weight_from_count(player_stats["stroke"][wing][direction])
    return out


def _build_return_weights(player_stats: dict, hand: str, proc: str) -> dict:
    out = {}
    for shot_key in RETURN_SHOTS[hand][proc]:
        if "Error" in shot_key:
            wing = "forehand" if shot_key.startswith("FH_") else "backhand"
            out[shot_key] = _weight_from_count(player_stats["return"][wing]["error"])
            continue
        wing, direction = _key_to_direction(shot_key)
        out[shot_key] = _weight_from_count(player_stats["return"][wing][direction])
    return out


def build_params_from_players(matchup: MatchupInput, stats_by_player: dict) -> dict:
    logger.debug("build_params_from_players: matchup=%s", matchup.model_dump())
    p1_name = resolve_player_name(matchup.player1_name, stats_by_player)
    p2_name = resolve_player_name(matchup.player2_name, stats_by_player)

    p1 = stats_by_player[p1_name]
    p2 = stats_by_player[p2_name]
    p1_hand = p1["handedness"]
    p2_hand = p2["handedness"]

    logger.debug(
        "build_params_from_players: resolved p1=%r (%s), p2=%r (%s)",
        p1_name,
        p1_hand,
        p2_name,
        p2_hand,
    )

    return {
        "player1_handedness": p1_hand,
        "player2_handedness": p2_hand,
        "match_name": f"{p1_name} vs {p2_name}",
        "player1_name": p1_name,
        "player2_name": p2_name,
        "end_score": matchup.end_score,
        "player1_serve_deuce": dict((k, _weight_from_count(v)) for k, v in p1["serve_1st"].items()),
        "player1_serve_deuce_2nd": dict((k, _weight_from_count(v)) for k, v in p1["serve_2nd"].items()),
        "player1_serve_ad": dict((k, _weight_from_count(v)) for k, v in p1["serve_1st"].items()),
        "player1_serve_ad_2nd": dict((k, _weight_from_count(v)) for k, v in p1["serve_2nd"].items()),
        "player2_serve_deuce": dict((k, _weight_from_count(v)) for k, v in p2["serve_1st"].items()),
        "player2_serve_deuce_2nd": dict((k, _weight_from_count(v)) for k, v in p2["serve_2nd"].items()),
        "player2_serve_ad": dict((k, _weight_from_count(v)) for k, v in p2["serve_1st"].items()),
        "player2_serve_ad_2nd": dict((k, _weight_from_count(v)) for k, v in p2["serve_2nd"].items()),
        "player1_stroke_deuce": _build_stroke_weights(p1, p1_hand, "de"),
        "player1_stroke_mid": _build_stroke_weights(p1, p1_hand, "mid"),
        "player1_stroke_ad": _build_stroke_weights(p1, p1_hand, "ad"),
        "player2_stroke_deuce": _build_stroke_weights(p2, p2_hand, "de"),
        "player2_stroke_mid": _build_stroke_weights(p2, p2_hand, "mid"),
        "player2_stroke_ad": _build_stroke_weights(p2, p2_hand, "ad"),
        "player1_return_backhand_deuce": _build_return_weights(p1, p1_hand, "bh_de"),
        "player1_return_backhand_ad": _build_return_weights(p1, p1_hand, "bh_ad"),
        "player1_return_forehand_deuce": _build_return_weights(p1, p1_hand, "fh_de"),
        "player1_return_forehand_ad": _build_return_weights(p1, p1_hand, "fh_ad"),
        "player2_return_backhand_deuce": _build_return_weights(p2, p2_hand, "bh_de"),
        "player2_return_backhand_ad": _build_return_weights(p2, p2_hand, "bh_ad"),
        "player2_return_forehand_deuce": _build_return_weights(p2, p2_hand, "fh_de"),
        "player2_return_forehand_ad": _build_return_weights(p2, p2_hand, "fh_ad"),
    }
