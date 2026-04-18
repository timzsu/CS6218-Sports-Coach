import logging
from pathlib import Path

from .data_retrieval import load_player_stats
from .logging_config import configure_logging
from .model_construction import MatchupInput, build_params_from_players
from .pat_runner import compute_win_rate
from .sensitivity import _load_knobs, _materialize_knobs, _tradeoff_tweak

configure_logging()
logger = logging.getLogger("pipeline.optimizer")

from tennis_coach.paths import DATA_CSV, GRADIENT_KNOBS_JSON as DEFAULT_KNOBS_JSON


def _point_estimate(result: dict) -> float:
    return (result["prob_lower"] + result["prob_upper"]) / 2.0


def optimize_win_rate_grid_from_json(payload: dict) -> dict:
    """Grid-search over user-selected dimensions and step sizes.

    Expected payload keys:
      - player1_name
      - player2_name
      - dimensions: list[str] (optional; default all supported)
      - step_sizes: list[float] (optional; default [0.02, 0.05, 0.1])
      - end_score: int (optional; default 7)
      - top_k: int (optional; default 3)
      - max_evaluations: int (optional; default 30)
      - knobs_json_path: str (optional)
    """
    matchup = MatchupInput(
        player1_name=payload["player1_name"],
        player2_name=payload["player2_name"],
        end_score=int(payload.get("end_score", 7)),
    )

    step_sizes = [float(x) for x in payload.get("step_sizes", [0.02, 0.05, 0.1])]
    if not step_sizes:
        raise ValueError("step_sizes must not be empty")

    top_k = int(payload.get("top_k", 3))
    max_evaluations = int(payload.get("max_evaluations", 30))
    if max_evaluations <= 0:
        raise ValueError("max_evaluations must be positive")

    knobs_path = payload.get("knobs_json_path")
    resolved_knobs = Path(knobs_path) if knobs_path else DEFAULT_KNOBS_JSON

    stats = load_player_stats(DATA_CSV)
    params = build_params_from_players(matchup, stats)

    baseline = compute_win_rate(params)
    baseline_point = _point_estimate(baseline)

    knob_defs = _load_knobs(resolved_knobs)
    knobs = _materialize_knobs(params, knob_defs)

    requested_dimensions = payload.get("dimensions")
    if requested_dimensions:
        requested_set = {d.strip().lower() for d in requested_dimensions}
        knobs = [k for k in knobs if k["name"].strip().lower() in requested_set]
        if not knobs:
            supported = [k["name"] for k in _materialize_knobs(params, knob_defs)]
            raise ValueError(f"No requested dimensions matched. Supported={supported}")

    evaluations = []
    eval_count = 0
    stop_reason = "completed"

    for knob in knobs:
        for frac in step_sizes:
            if eval_count >= max_evaluations:
                stop_reason = "max_evaluations_reached"
                break

            tweaked, moved = _tradeoff_tweak(
                params,
                knob["bucket"],
                knob["increase_key"],
                knob["decrease_key"],
                frac,
            )

            if tweaked is None:
                point = baseline_point
                delta_pp = 0.0
            else:
                out = compute_win_rate(tweaked)
                point = _point_estimate(out)
                delta_pp = (point - baseline_point) * 100.0

            evaluations.append(
                {
                    "dimension": knob["name"],
                    "step_size": frac,
                    "moved_weight": moved,
                    "win_percentage": round(point * 100.0, 4),
                    "improvement_percentage_points": round(delta_pp, 4),
                    "advice": knob["advice"],
                }
            )
            eval_count += 1

        if stop_reason != "completed":
            break

    evaluations.sort(key=lambda x: x["improvement_percentage_points"], reverse=True)
    best = evaluations[0] if evaluations else None

    logger.debug(
        "optimize_win_rate_grid_from_json: done p1=%s p2=%s evals=%d stop_reason=%s",
        matchup.player1_name,
        matchup.player2_name,
        eval_count,
        stop_reason,
    )

    return {
        "player1_name": params["player1_name"],
        "player2_name": params["player2_name"],
        "baseline_win_percentage": round(baseline_point * 100.0, 4),
        "total_evaluations": eval_count,
        "stop_reason": stop_reason,
        "best_configuration": best,
        "top_configurations": evaluations[: max(1, top_k)],
        "all_configurations": evaluations,
    }
