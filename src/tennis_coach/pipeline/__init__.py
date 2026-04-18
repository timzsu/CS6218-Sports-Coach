__all__ = [
    "compute_win_rate_from_players",
    "MatchupInput",
    "set_debug_logging",
    "configure_logging",
    "gradient_advice_for_players",
    "gradient_advice_from_json",
    "gradient_for_dimension_from_json",
    "list_supported_dimensions",
    "get_player_profile",
]


def __getattr__(name):
    if name == "compute_win_rate_from_players":
        from .entrypoint import compute_win_rate_from_players
        return compute_win_rate_from_players
    if name == "MatchupInput":
        from .model_construction import MatchupInput
        return MatchupInput
    if name == "set_debug_logging":
        from .logging_config import set_debug_logging
        return set_debug_logging
    if name == "configure_logging":
        from .logging_config import configure_logging
        return configure_logging
    if name == "gradient_advice_for_players":
        from .sensitivity import gradient_advice_for_players
        return gradient_advice_for_players
    if name == "gradient_advice_from_json":
        from .sensitivity import gradient_advice_from_json
        return gradient_advice_from_json
    if name == "gradient_for_dimension_from_json":
        from .sensitivity import gradient_for_dimension_from_json
        return gradient_for_dimension_from_json
    if name == "list_supported_dimensions":
        from .sensitivity import list_supported_dimensions
        return list_supported_dimensions
    if name == "get_player_profile":
        from .data_retrieval import get_player_profile
        return get_player_profile
    raise AttributeError(name)
