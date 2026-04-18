import logging
import re

from tennis_coach.paths import DATA_CSV, SCRIPTS_DIR
from .data_retrieval import load_player_stats
from .logging_config import configure_logging
from .model_construction import MatchupInput, build_params_from_players
from .pat_runner import compute_win_rate

configure_logging()
logger = logging.getLogger("pipeline.entrypoint")


def compute_win_rate_from_players(player1_name: str, player2_name: str, end_score: int = 7) -> dict:
    """High-level entrypoint: names -> validated params -> PAT execution."""
    logger.debug(
        "compute_win_rate_from_players: start player1=%r player2=%r end_score=%d",
        player1_name,
        player2_name,
        end_score,
    )
    matchup = MatchupInput(player1_name=player1_name, player2_name=player2_name, end_score=end_score)
    stats = load_player_stats(DATA_CSV)
    logger.debug("compute_win_rate_from_players: loaded stats players=%d", len(stats))
    params = build_params_from_players(matchup, stats)

    safe_p1 = re.sub(r"[^A-Za-z0-9]+", "_", params["player1_name"]).strip("_")
    safe_p2 = re.sub(r"[^A-Za-z0-9]+", "_", params["player2_name"]).strip("_")
    matchup_path = SCRIPTS_DIR / f"matchup_{safe_p1}_vs_{safe_p2}.pcsp"
    logger.debug("compute_win_rate_from_players: matchup_path=%s", matchup_path)
    logger.debug(
        "compute_win_rate_from_players: PAT params handedness p1=%s p2=%s",
        params["player1_handedness"],
        params["player2_handedness"],
    )

    result = compute_win_rate(params, persist_pcsp_path=matchup_path)
    point = (result["prob_lower"] + result["prob_upper"]) / 2.0
    result["point_estimate"] = point
    result["winning_percentage"] = round(point * 100.0, 4)
    result["matchup_pcsp"] = str(matchup_path)
    result["player1_name"] = params["player1_name"]
    result["player2_name"] = params["player2_name"]
    logger.debug(
        "compute_win_rate_from_players: done p1=%s p2=%s win%%=%.4f",
        result["player1_name"],
        result["player2_name"],
        result["winning_percentage"],
    )
    return result
