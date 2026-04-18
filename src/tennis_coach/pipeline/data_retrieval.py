import csv
import difflib
import logging
import re
from collections import defaultdict
from pathlib import Path

from tennis_coach.paths import DATA_CSV
from .logging_config import configure_logging

configure_logging()
logger = logging.getLogger("pipeline.data_retrieval")

_PLAYER_STATS_CACHE = {}


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _to_handedness(hand_code: str) -> str:
    code = (hand_code or "").strip().upper()
    if code in {"RH", "R", "RIGHT"}:
        return "right"
    if code in {"LH", "L", "LEFT"}:
        return "left"
    return "right"


def _new_player_stats(handedness: str) -> dict:
    return {
        "handedness": handedness,
        "serve_1st": {"ServeT_in": 0, "ServeWide_in": 0, "ServeBody_in": 0, "Serve_err": 0},
        "serve_2nd": {"ServeT_in": 0, "ServeWide_in": 0, "ServeBody_in": 0, "Serve_err": 0},
        "stroke": {
            "forehand": {"crosscourt": 0, "downline": 0, "insidein": 0, "insideout": 0, "downmid": 0},
            "backhand": {"crosscourt": 0, "downline": 0, "insidein": 0, "insideout": 0, "downmid": 0},
            "error": 0,
        },
        "return": {
            "forehand": {"crosscourt": 0, "downline": 0, "insidein": 0, "insideout": 0, "downmid": 0, "error": 0},
            "backhand": {"crosscourt": 0, "downline": 0, "insidein": 0, "insideout": 0, "downmid": 0, "error": 0},
        },
    }


def _detect_direction(text: str) -> str:
    if "inside-out" in text or "inside out" in text:
        return "insideout"
    if "inside-in" in text or "inside in" in text:
        return "insidein"
    if "crosscourt" in text or "cross-court" in text:
        return "crosscourt"
    if "down the line" in text or "downline" in text:
        return "downline"
    if "down the middle" in text or "down middle" in text or "downmid" in text:
        return "downmid"
    return ""


def _ensure_player(stats_by_player: dict, player_name: str, hand_code: str) -> dict:
    if player_name not in stats_by_player:
        stats_by_player[player_name] = _new_player_stats(_to_handedness(hand_code))
    return stats_by_player[player_name]


def load_player_stats(data_csv: Path) -> dict:
    logger.debug("load_player_stats: start data_csv=%s", data_csv)
    key = str(data_csv.resolve())
    if key in _PLAYER_STATS_CACHE:
        logger.debug("load_player_stats: cache hit key=%s players=%d", key, len(_PLAYER_STATS_CACHE[key]))
        return _PLAYER_STATS_CACHE[key]

    if not data_csv.exists():
        raise FileNotFoundError(f"Dataset not found at {data_csv}")

    stats_by_player = {}
    row_count = 0
    with data_csv.open("r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        for row in reader:
            row_count += 1
            if len(row) < 5:
                continue

            striker = row[0].strip()
            opponent = row[1].strip()
            striker_hand = row[2].strip()
            opponent_hand = row[3].strip()
            desc = (row[-1] or "").strip().lower()

            if not striker or not opponent:
                continue

            striker_stats = _ensure_player(stats_by_player, striker, striker_hand)
            opponent_stats = _ensure_player(stats_by_player, opponent, opponent_hand)

            if "serve" in desc:
                serve_dict = striker_stats["serve_2nd"] if "2nd serve" in desc else striker_stats["serve_1st"]
                if "wide" in desc:
                    serve_dict["ServeWide_in"] += 1
                elif "down the t" in desc or " down t" in desc:
                    serve_dict["ServeT_in"] += 1
                elif "body" in desc:
                    serve_dict["ServeBody_in"] += 1
                elif "fault" in desc or "out" in desc:
                    serve_dict["Serve_err"] += 1
                else:
                    serve_dict["ServeBody_in"] += 1
                continue

            wing = ""
            if "backhand" in desc:
                wing = "backhand"
            elif "forehand" in desc:
                wing = "forehand"

            direction = _detect_direction(desc)
            is_error = ("error" in desc) or (" miss" in desc) or ("net" in desc and "serve" not in desc)

            if "return" in desc and wing:
                if is_error:
                    opponent_stats["return"][wing]["error"] += 1
                elif direction:
                    opponent_stats["return"][wing][direction] += 1
                else:
                    opponent_stats["return"][wing]["downmid"] += 1
                continue

            if wing:
                if is_error:
                    striker_stats["stroke"]["error"] += 1
                elif direction:
                    striker_stats["stroke"][wing][direction] += 1
                else:
                    striker_stats["stroke"][wing]["downmid"] += 1

    _PLAYER_STATS_CACHE[key] = stats_by_player
    logger.debug(
        "load_player_stats: complete key=%s rows=%d players=%d",
        key,
        row_count,
        len(stats_by_player),
    )
    return stats_by_player


def resolve_player_name(player_query: str, stats_by_player: dict) -> str:
    logger.debug("resolve_player_name: query=%r", player_query)
    names = list(stats_by_player.keys())
    if not names:
        raise ValueError("No players loaded from dataset.")

    q = _normalize_name(player_query)
    norm_to_names = defaultdict(list)
    surname_to_names = defaultdict(list)
    for name in names:
        n = _normalize_name(name)
        norm_to_names[n].append(name)
        parts = n.split()
        if parts:
            surname_to_names[parts[-1]].append(name)

    if q in norm_to_names:
        matches = norm_to_names[q]
        if len(matches) == 1:
            logger.debug("resolve_player_name: exact match=%r", matches[0])
            return matches[0]
        raise ValueError(f"Ambiguous full-name match for '{player_query}': {sorted(matches)[:10]}")

    if q in surname_to_names:
        matches = sorted(set(surname_to_names[q]))
        if len(matches) == 1:
            logger.debug("resolve_player_name: surname match=%r", matches[0])
            return matches[0]
        raise ValueError(f"Ambiguous surname '{player_query}'. Candidates: {matches[:10]}")

    close = difflib.get_close_matches(player_query, names, n=5, cutoff=0.7)
    if close:
        raise ValueError(f"Player '{player_query}' not found. Did you mean: {close}?")
    raise ValueError(f"Player '{player_query}' not found in dataset.")


def _compute_percentages(count_dict: dict) -> dict:
    """Convert {key: count} to {key_pct: rounded_float} with a 'total' field."""
    total = sum(count_dict.values())
    if total == 0:
        return {f"{k}_pct": 0.0 for k in count_dict} | {"total": 0}
    return {f"{k}_pct": round(v / total * 100, 1) for k, v in count_dict.items()} | {"total": total}


def get_player_profile(player_name: str) -> dict:
    """Return a player's aggregated statistics with computed percentages.

    Raises ValueError if the player cannot be resolved.
    """
    stats = load_player_stats(DATA_CSV)
    resolved = resolve_player_name(player_name, stats)
    raw = stats[resolved]

    # Serve percentages
    first_serve = _compute_percentages(raw["serve_1st"])
    second_serve = _compute_percentages(raw["serve_2nd"])

    # Rally percentages
    fh_total = sum(raw["stroke"]["forehand"].values())
    bh_total = sum(raw["stroke"]["backhand"].values())
    rally_errors = raw["stroke"]["error"]
    all_rally = fh_total + bh_total + rally_errors
    error_rate_pct = round(rally_errors / all_rally * 100, 1) if all_rally > 0 else 0.0

    fh_pcts = _compute_percentages(raw["stroke"]["forehand"])
    bh_pcts = _compute_percentages(raw["stroke"]["backhand"])

    # Return-of-serve percentages (error is inside the dict)
    fh_return = _compute_percentages(raw["return"]["forehand"])
    bh_return = _compute_percentages(raw["return"]["backhand"])

    return {
        "player_name": resolved,
        "handedness": raw["handedness"],
        "serve": {
            "first_serve": first_serve,
            "second_serve": second_serve,
        },
        "rally": {
            "forehand": fh_pcts,
            "backhand": bh_pcts,
            "error_rate_pct": error_rate_pct,
        },
        "return_of_serve": {
            "forehand": fh_return,
            "backhand": bh_return,
        },
        "total_events": all_rally + first_serve["total"] + second_serve["total"]
                        + fh_return["total"] + bh_return["total"],
    }
