import copy
import json
import logging
from pathlib import Path

from .data_retrieval import load_player_stats
from .logging_config import configure_logging
from .model_construction import MatchupInput, build_params_from_players
from .pat_runner import compute_win_rate

configure_logging()
logger = logging.getLogger("pipeline.sensitivity")

from tennis_coach.paths import DATA_CSV, GRADIENT_KNOBS_JSON as DEFAULT_KNOBS_JSON


def _point_estimate(result: dict) -> float:
    return (result["prob_lower"] + result["prob_upper"]) / 2.0


def _pick_non_error_key(keys: list[str]) -> str:
    for pref in ("CrossCourt", "Crosscourt", "DownLine", "Downline", "InsideOut", "InsideIn", "DownMid"):
        for k in keys:
            if pref in k and "Error" not in k:
                return k
    for k in keys:
        if "Error" not in k:
            return k
    return keys[0]


def _pick_error_key(keys: list[str]) -> str:
    for k in keys:
        if "Error" in k:
            return k
    return keys[-1]


def _tradeoff_tweak(params: dict, bucket: str, inc_key: str, dec_key: str, frac: float) -> tuple[dict | None, int]:
    tweaked = copy.deepcopy(params)
    group = tweaked[bucket]

    if inc_key not in group or dec_key not in group:
        return None, 0

    proposed = max(1, int(round(group[dec_key] * frac)))
    room = group[dec_key] - 1
    move = min(proposed, room)
    if move <= 0:
        return None, 0

    group[inc_key] += move
    group[dec_key] -= move
    return tweaked, move


def _resolve_selector(keys: list[str], selector: str) -> str:
    if selector == "first_non_error":
        return _pick_non_error_key(keys)
    if selector == "error_key":
        return _pick_error_key(keys)
    raise ValueError(f"Unsupported selector '{selector}'")


def _load_knobs(knobs_json_path: Path) -> list[dict]:
    logger.debug("_load_knobs: path=%s", knobs_json_path)
    if not knobs_json_path.exists():
        raise FileNotFoundError(f"Knobs json not found: {knobs_json_path}")
    knobs = json.loads(knobs_json_path.read_text(encoding="utf-8"))
    if not isinstance(knobs, list):
        raise ValueError("Knobs json must be a list of knob definitions.")
    return knobs


def _materialize_knobs(params: dict, knob_defs: list[dict]) -> list[dict]:
    out = []
    for knob in knob_defs:
        bucket = knob["bucket"]
        keys = list(params[bucket].keys())

        inc_key = knob.get("increase_key")
        dec_key = knob.get("decrease_key")

        if inc_key is None:
            inc_key = _resolve_selector(keys, knob["increase_key_selector"])
        if dec_key is None:
            dec_key = _resolve_selector(keys, knob["decrease_key_selector"])

        out.append(
            {
                "name": knob["name"],
                "bucket": bucket,
                "increase_key": inc_key,
                "decrease_key": dec_key,
                "advice": knob["advice"],
            }
        )
    return out


def gradient_advice_for_players(
    player1_name: str,
    player2_name: str,
    end_score: int = 7,
    tweak_fraction: float = 0.05,
    knobs_json_path: Path | None = None,
) -> dict:
    """Estimate local gradients by slight representative parameter tweaks and return advice."""
    logger.debug(
        "gradient_advice_for_players: start p1=%r p2=%r end_score=%d tweak_fraction=%.4f",
        player1_name,
        player2_name,
        end_score,
        tweak_fraction,
    )

    matchup = MatchupInput(player1_name=player1_name, player2_name=player2_name, end_score=end_score)
    stats = load_player_stats(DATA_CSV)
    params = build_params_from_players(matchup, stats)

    baseline = compute_win_rate(params)
    baseline_point = _point_estimate(baseline)
    logger.debug("gradient_advice_for_players: baseline_point=%.6f", baseline_point)

    analyses = []
    knob_defs = _load_knobs(knobs_json_path or DEFAULT_KNOBS_JSON)
    knobs = _materialize_knobs(params, knob_defs)
    for knob in knobs:
        tweaked, moved = _tradeoff_tweak(
            params,
            knob["bucket"],
            knob["increase_key"],
            knob["decrease_key"],
            tweak_fraction,
        )
        if tweaked is None:
            analyses.append(
                {
                    "name": knob["name"],
                    "bucket": knob["bucket"],
                    "increase_key": knob["increase_key"],
                    "decrease_key": knob["decrease_key"],
                    "moved_weight": 0,
                    "baseline_point": baseline_point,
                    "new_point": baseline_point,
                    "delta_point": 0.0,
                    "delta_percentage_points": 0.0,
                    "advice": knob["advice"],
                }
            )
            continue

        out = compute_win_rate(tweaked)
        point = _point_estimate(out)
        delta = point - baseline_point
        analyses.append(
            {
                "name": knob["name"],
                "bucket": knob["bucket"],
                "increase_key": knob["increase_key"],
                "decrease_key": knob["decrease_key"],
                "moved_weight": moved,
                "baseline_point": baseline_point,
                "new_point": point,
                "delta_point": delta,
                "delta_percentage_points": delta * 100.0,
                "advice": knob["advice"],
            }
        )

    analyses.sort(key=lambda x: x["delta_point"], reverse=True)

    recommendations = []
    for item in analyses[:3]:
        recommendations.append(
            {
                "parameter": item["name"],
                "expected_gain_percentage_points": round(item["delta_percentage_points"], 4),
                "advice": item["advice"],
            }
        )

    return {
        "player1_name": params["player1_name"],
        "player2_name": params["player2_name"],
        "baseline_win_percentage": round(baseline_point * 100.0, 4),
        "tweak_fraction": tweak_fraction,
        "gradient_estimates": analyses,
        "recommendations": recommendations,
    }


def gradient_advice_from_json(payload: dict) -> dict:
    """JSON input entrypoint for gradient/advice test case."""
    matchup = MatchupInput(
        player1_name=payload["player1_name"],
        player2_name=payload["player2_name"],
        end_score=int(payload.get("end_score", 7)),
    )
    tweak_fraction = float(payload.get("tweak_fraction", 0.05))
    knobs_path = payload.get("knobs_json_path")
    resolved_knobs = Path(knobs_path) if knobs_path else None

    return gradient_advice_for_players(
        player1_name=matchup.player1_name,
        player2_name=matchup.player2_name,
        end_score=matchup.end_score,
        tweak_fraction=tweak_fraction,
        knobs_json_path=resolved_knobs,
    )


def list_supported_dimensions(knobs_json_path: Path | None = None) -> list[str]:
    knob_defs = _load_knobs(knobs_json_path or DEFAULT_KNOBS_JSON)
    return [k["name"] for k in knob_defs]


def list_dimensions_with_descriptions(knobs_json_path: Path | None = None) -> list[dict]:
    """Return [{name, description}] for all supported dimensions."""
    knob_defs = _load_knobs(knobs_json_path or DEFAULT_KNOBS_JSON)
    return [{"name": k["name"], "description": k["advice"]} for k in knob_defs]


def gradient_for_dimension_from_json(payload: dict) -> dict:
    """Compute gradient impact for a single requested dimension.

    Expected payload keys:
      - player1_name
      - player2_name
      - dimension
      - tweak_fraction (optional, default 0.05)
      - end_score (optional, default 7)
      - knobs_json_path (optional)
    """
    full = gradient_advice_from_json(payload)
    requested = (payload.get("dimension") or "").strip().lower()
    if not requested:
        raise ValueError("Missing required field 'dimension'.")

    match_item = None
    for item in full["gradient_estimates"]:
        if item["name"].strip().lower() == requested:
            match_item = item
            break

    if match_item is None:
        supported = [item["name"] for item in full["gradient_estimates"]]
        raise ValueError(
            "Unsupported dimension. "
            f"Requested='{payload.get('dimension')}'. Supported={supported}"
        )

    return {
        "player1_name": full["player1_name"],
        "player2_name": full["player2_name"],
        "baseline_win_percentage": full["baseline_win_percentage"],
        "dimension": match_item["name"],
        "tweak_fraction": full["tweak_fraction"],
        "expected_gain_percentage_points": round(match_item["delta_percentage_points"], 4),
        "details": match_item,
    }
