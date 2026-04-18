"""
Test script for verifying LLM planning ability in the tennis coach agent.

Uses dry_run=True so the PAT simulation is never executed — only the LLM's planning
step (which tool to call and with what parameters) is evaluated.

Usage
-----
    # Run all test cases:
    python src/test_planning.py

    # Verbose — show arguments for every case, pass or fail:
    python src/test_planning.py -v

    # Run a subset by ID:
    python src/test_planning.py --cases pred_basic sens_rally_errors

    # Output results as JSON (for CI / further processing):
    python src/test_planning.py --json

Exit code: 0 if all cases pass, 1 if any fail.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

logger = logging.getLogger("pipeline.test_planning")

# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------
# Each case has:
#   id            – unique identifier used with --cases flag
#   question      – natural-language question sent to the LLM
#   expected_tool – one of: compute_win_rate | compute_sensitivity | optimize_win_rate
#   expected_params – dict of {param_key: rule_dict} to validate extracted arguments
#
# Rule dicts (all optional; only the keys present are checked):
#   {"contains": "federer"}       → str(value).lower() must contain "federer"
#   {"contains_any": ["a", "b"]} → str(value).lower() must contain at least one
#   {"equals": 10}                → int(value) == 10
#   {"in_range": [0.001, 0.5]}   → float(value) in [lo, hi]  (field may be absent)
#   {"valid_enum": True}          → value must be in the dimension enum
# ---------------------------------------------------------------------------

TEST_CASES: list[dict] = [
    # ------------------------------------------------------------------
    # compute_win_rate — prediction questions
    # ------------------------------------------------------------------
    {
        "id": "pred_basic",
        "question": "Who wins a tiebreak between Sinner and Djokovic?",
        "expected_tool": "compute_win_rate",
        "expected_params": {
            "player1_name": {"contains_any": ["sinner", "djokovic"]},
            "player2_name": {"contains_any": ["sinner", "djokovic"]},
        },
    },
    {
        "id": "pred_explicit_score",
        "question": "What is Nadal's win probability against Federer in a first-to-10 tiebreak?",
        "expected_tool": "compute_win_rate",
        "expected_params": {
            "player1_name": {"contains_any": ["nadal", "federer"]},
            "player2_name": {"contains_any": ["nadal", "federer"]},
            "end_score": {"equals": 10},
        },
    },
    {
        "id": "pred_women",
        "question": "Would Swiatek beat Sabalenka in a tiebreak?",
        "expected_tool": "compute_win_rate",
        "expected_params": {
            "player1_name": {"contains_any": ["swiatek", "sabalenka"]},
            "player2_name": {"contains_any": ["swiatek", "sabalenka"]},
        },
    },
    {
        "id": "pred_reversed_phrasing",
        "question": "Can Alcaraz win against Djokovic?",
        "expected_tool": "compute_win_rate",
        "expected_params": {
            "player1_name": {"contains_any": ["alcaraz", "djokovic"]},
            "player2_name": {"contains_any": ["alcaraz", "djokovic"]},
        },
    },

    # ------------------------------------------------------------------
    # compute_sensitivity — single-dimension impact questions
    # ------------------------------------------------------------------
    {
        "id": "sens_deuce_serve",
        "question": (
            "How much does improving Sinner's deuce-side first serve affect "
            "his win rate against Djokovic?"
        ),
        "expected_tool": "compute_sensitivity",
        "expected_params": {
            "player1_name": {"contains": "sinner"},
            "player2_name": {"contains": "djokovic"},
            "dimension": {"valid_enum": True},
        },
    },
    {
        "id": "sens_rally_errors",
        "question": (
            "If Nadal reduces his mid-rally unforced errors by 5% against Federer, "
            "how does his win chance change?"
        ),
        "expected_tool": "compute_sensitivity",
        "expected_params": {
            "player1_name": {"contains": "nadal"},
            "player2_name": {"contains": "federer"},
            "dimension": {"valid_enum": True},
            "tweak_fraction": {"in_range": [0.001, 0.5]},
        },
    },
    {
        "id": "sens_ad_serve",
        "question": (
            "What is the impact of Alcaraz improving his ad-side first serve quality "
            "against Djokovic?"
        ),
        "expected_tool": "compute_sensitivity",
        "expected_params": {
            "player1_name": {"contains_any": ["alcaraz", "djokovic"]},
            "dimension": {"valid_enum": True},
        },
    },
    {
        "id": "sens_backhand_return",
        "question": (
            "How important is Sinner's backhand return quality on the deuce side "
            "in a tiebreak against Medvedev?"
        ),
        "expected_tool": "compute_sensitivity",
        "expected_params": {
            "player1_name": {"contains_any": ["sinner", "medvedev"]},
            "dimension": {"valid_enum": True},
        },
    },

    # ------------------------------------------------------------------
    # get_player_stats — player profile queries
    # ------------------------------------------------------------------
    {
        "id": "stats_basic",
        "question": "What are Sinner's serve statistics?",
        "expected_tool": "get_player_stats",
        "expected_params": {
            "player_name": {"contains": "sinner"},
        },
    },
    {
        "id": "stats_style",
        "question": "Tell me about Djokovic's playing style and shot patterns.",
        "expected_tool": "get_player_stats",
        "expected_params": {
            "player_name": {"contains": "djokovic"},
        },
    },

    # ------------------------------------------------------------------
    # Ambiguous / boundary cases
    # ------------------------------------------------------------------
    {
        "id": "ambig_single_impact",
        # Mentions a single named dimension → should use sensitivity
        "question": (
            "What is the impact of improving Sinner's deuce rally shot quality "
            "against Djokovic?"
        ),
        "expected_tool": "compute_sensitivity",
        "expected_params": {
            "dimension": {"valid_enum": True},
        },
    },
]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _get_valid_dimensions() -> set[str]:
    from tennis_coach.agents.tool_schemas import build_tool_schemas
    schemas = build_tool_schemas()
    for schema in schemas:
        fn = schema["function"]
        if fn["name"] == "compute_sensitivity":
            return set(fn["parameters"]["properties"]["dimension"]["enum"])
    return set()


def _check_param(key: str, actual_args: dict, rule: dict, valid_dims: set[str]) -> tuple[bool, str]:
    """Return (passed, failure_reason). Empty reason string means pass."""
    val = actual_args.get(key)

    if "contains" in rule:
        if val is None:
            return False, f"'{key}' missing from arguments"
        if rule["contains"].lower() not in str(val).lower():
            return False, f"'{key}'={val!r} does not contain {rule['contains']!r}"

    if "contains_any" in rule:
        if val is None:
            return False, f"'{key}' missing from arguments"
        if not any(opt.lower() in str(val).lower() for opt in rule["contains_any"]):
            return False, f"'{key}'={val!r} does not match any of {rule['contains_any']}"

    if "equals" in rule:
        if val is None:
            return False, f"'{key}' missing from arguments"
        try:
            if int(val) != int(rule["equals"]):
                return False, f"'{key}'={val!r} != expected {rule['equals']}"
        except (ValueError, TypeError):
            return False, f"'{key}'={val!r} is not a number, expected {rule['equals']}"

    if "in_range" in rule:
        lo, hi = rule["in_range"]
        if val is None:
            return True, ""  # optional numeric field — absence is acceptable
        try:
            fval = float(val)
            if not (lo <= fval <= hi):
                return False, f"'{key}'={fval} out of range [{lo}, {hi}]"
        except (ValueError, TypeError):
            return False, f"'{key}'={val!r} is not numeric"

    if rule.get("valid_enum"):
        if val is None:
            return False, f"'{key}' missing (required enum field)"
        if val not in valid_dims:
            return False, f"'{key}'={val!r} is not a valid dimension (hallucinated or wrong)"

    return True, ""


def evaluate_test_case(tc: dict, valid_dims: set[str]) -> dict:
    """Run one test case via dry_run and return a result dict."""
    from tennis_coach.agents.coach_agent import run_coach_agent

    result: dict = {
        "id": tc["id"],
        "question": tc["question"],
        "expected_tool": tc["expected_tool"],
        "passed": False,
        "failures": [],
        "actual_tool": None,
        "actual_arguments": None,
    }

    try:
        out = run_coach_agent(tc["question"], dry_run=True)
    except Exception as exc:
        result["failures"].append(f"agent raised exception: {exc}")
        return result

    planned_calls: list[dict] = out.get("planned_tool_calls", [])

    if not planned_calls:
        result["failures"].append("LLM made no tool calls — expected at least one")
        return result

    # Evaluate the first planned tool call
    first_call = planned_calls[0]
    actual_tool: str = first_call.get("tool_name", "")
    actual_args: dict = first_call.get("arguments", {})
    result["actual_tool"] = actual_tool
    result["actual_arguments"] = actual_args

    valid_tool_names = {"compute_win_rate", "compute_sensitivity", "get_player_stats"}
    if actual_tool not in valid_tool_names:
        result["failures"].append(f"tool {actual_tool!r} is not a known tool name")

    if actual_tool != tc["expected_tool"]:
        result["failures"].append(
            f"wrong tool selected: expected {tc['expected_tool']!r}, got {actual_tool!r}"
        )

    for param_key, param_rule in tc.get("expected_params", {}).items():
        passed, reason = _check_param(param_key, actual_args, param_rule, valid_dims)
        if not passed:
            result["failures"].append(reason)

    result["passed"] = len(result["failures"]) == 0
    return result


# ---------------------------------------------------------------------------
# Multi-step test cases (natural questions, no explicit data retrieval asks)
# ---------------------------------------------------------------------------

MULTI_STEP_TEST_CASES: list[dict] = [
    {
        "id": "multi_coaching_strategy",
        "question": "How can Sinner improve his game to beat Djokovic in a tiebreak?",
        "mode": "multi_step",
        "max_iterations": 10,
        "expected_tool_sequence": {
            "min_calls": 4,
            "must_include": ["compute_win_rate", "compute_sensitivity"],
        },
    },
    {
        "id": "multi_full_analysis",
        "question": (
            "Give me a complete analysis of a Nadal vs Federer tiebreak "
            "and what Nadal should work on."
        ),
        "mode": "multi_step",
        "max_iterations": 10,
        "expected_tool_sequence": {
            "min_calls": 4,
            "must_include": ["compute_win_rate", "compute_sensitivity"],
        },
    },
    {
        "id": "multi_weakness_exploit",
        "question": "What are the biggest weaknesses Alcaraz can exploit against Djokovic?",
        "mode": "multi_step",
        "max_iterations": 10,
        "expected_tool_sequence": {
            "min_calls": 3,
            "must_include": ["compute_sensitivity"],
        },
    },
    {
        "id": "multi_serve_vs_rally",
        "question": (
            "Should Sinner focus on improving his serve or his rally game "
            "against Djokovic?"
        ),
        "mode": "multi_step",
        "max_iterations": 10,
        "expected_tool_sequence": {
            "min_calls": 2,
            "must_include": ["compute_sensitivity"],
        },
    },
    {
        "id": "multi_predict_and_advise",
        "question": "What are Sinner's chances against Djokovic, and how could he improve them?",
        "mode": "multi_step",
        "max_iterations": 10,
        "expected_tool_sequence": {
            "min_calls": 3,
            "must_include": ["compute_win_rate", "compute_sensitivity"],
        },
    },
]


# ---------------------------------------------------------------------------
# Mock dispatch for multi-step tests (no PAT needed)
# ---------------------------------------------------------------------------

def _mock_dispatch(tool_name: str, arguments: dict) -> dict:
    """Return synthetic tool results so multi-step tests run without PAT."""
    if tool_name == "get_player_stats":
        return {
            "player_name": arguments.get("player_name", "Unknown"),
            "handedness": "right",
            "serve": {
                "first_serve": {"ServeT_in_pct": 30.0, "ServeWide_in_pct": 25.0,
                                "ServeBody_in_pct": 25.0, "Serve_err_pct": 20.0, "total": 5000},
                "second_serve": {"ServeT_in_pct": 20.0, "ServeWide_in_pct": 30.0,
                                 "ServeBody_in_pct": 30.0, "Serve_err_pct": 20.0, "total": 3000},
            },
            "rally": {
                "forehand": {"crosscourt_pct": 35.0, "downline_pct": 15.0,
                             "insidein_pct": 5.0, "insideout_pct": 20.0,
                             "downmid_pct": 25.0, "total": 8000},
                "backhand": {"crosscourt_pct": 30.0, "downline_pct": 12.0,
                             "insidein_pct": 8.0, "insideout_pct": 18.0,
                             "downmid_pct": 32.0, "total": 7000},
                "error_rate_pct": 15.0,
            },
            "return_of_serve": {
                "forehand": {"crosscourt_pct": 28.0, "downline_pct": 10.0,
                             "error_pct": 18.0, "total": 3000},
                "backhand": {"crosscourt_pct": 25.0, "downline_pct": 8.0,
                             "error_pct": 22.0, "total": 2500},
            },
            "total_events": 28500,
        }

    if tool_name == "compute_win_rate":
        return {
            "player1_name": arguments.get("player1_name", "Player1"),
            "player2_name": arguments.get("player2_name", "Player2"),
            "prob_lower": 0.37,
            "prob_upper": 0.39,
            "point_estimate": 0.38,
            "winning_percentage": 38.0,
        }

    if tool_name == "compute_sensitivity":
        dim = arguments.get("dimension", "unknown")
        # Return varied gains so the LLM has something to compare
        gains = {
            "P1 Deuce 1st Serve Quality": 0.8,
            "P1 Ad 1st Serve Quality": 0.5,
            "P1 Deuce 2nd Serve Quality": 0.3,
            "P1 Deuce Rally Shot Quality": 1.5,
            "P1 Mid Rally Shot Quality": 2.3,
            "P1 Ad Rally Shot Quality": 1.1,
            "P1 Deuce FH Return Quality": 0.9,
            "P1 Deuce BH Return Quality": 0.7,
        }
        gain = gains.get(dim, 1.0)
        return {
            "dimension": dim,
            "tweak_fraction": arguments.get("tweak_fraction", 0.02),
            "baseline_win_pct": 38.0,
            "tweaked_win_pct": 38.0 + gain,
            "expected_gain_percentage_points": gain,
        }

    return {"error": f"Unknown tool: {tool_name}"}


def _validate_sequence(actual_tools: list[str], rules: dict) -> list[str]:
    """Return list of failure reasons for a multi-step tool call sequence."""
    failures = []

    min_calls = rules.get("min_calls", 1)
    if len(actual_tools) < min_calls:
        failures.append(
            f"Expected at least {min_calls} tool calls, got {len(actual_tools)}"
        )

    actual_set = set(actual_tools)
    for tool in rules.get("must_include", []):
        if tool not in actual_set:
            failures.append(f"Missing required tool call: {tool}")

    for tool in rules.get("forbidden", []):
        if tool in actual_set:
            failures.append(f"Forbidden tool was called: {tool}")

    for before, after in rules.get("ordered_pairs", []):
        if before in actual_tools and after in actual_tools:
            first_idx = actual_tools.index(before)
            last_idx = len(actual_tools) - 1 - actual_tools[::-1].index(after)
            if first_idx > last_idx:
                failures.append(f"Ordering violation: {before} should come before {after}")

    return failures


def evaluate_multi_step_case(tc: dict, valid_dims: set[str]) -> dict:
    """Run a multi-step test case with mock tool dispatch (no PAT needed)."""
    import tennis_coach.agents.coach_agent as coach_module
    from tennis_coach.agents.coach_agent import run_coach_agent

    result: dict = {
        "id": tc["id"],
        "question": tc["question"],
        "mode": "multi_step",
        "passed": False,
        "failures": [],
        "actual_tools": [],
        "actual_calls": [],
    }

    # Monkeypatch dispatch_tool where it is used (imported by name in coach_agent)
    original_dispatch = coach_module.dispatch_tool
    coach_module.dispatch_tool = _mock_dispatch

    try:
        out = run_coach_agent(
            tc["question"],
            dry_run=False,
            max_iterations=tc.get("max_iterations", 10),
        )
    except Exception as exc:
        result["failures"].append(f"agent raised exception: {exc}")
        return result
    finally:
        coach_module.dispatch_tool = original_dispatch

    calls_made = out.get("tool_calls_made", [])
    actual_tools = [c["tool_name"] for c in calls_made]
    result["actual_tools"] = actual_tools
    result["actual_calls"] = [
        {"tool_name": c["tool_name"], "arguments": c.get("arguments", {})}
        for c in calls_made
    ]

    # Validate tool names
    valid_names = {"compute_win_rate", "compute_sensitivity", "get_player_stats"}
    for t in actual_tools:
        if t not in valid_names:
            result["failures"].append(f"Unknown tool called: {t!r}")

    # Validate sequence rules
    rules = tc.get("expected_tool_sequence", {})
    result["failures"].extend(_validate_sequence(actual_tools, rules))

    # Validate that sensitivity calls use valid dimensions
    for call in calls_made:
        if call["tool_name"] == "compute_sensitivity":
            dim = call.get("arguments", {}).get("dimension")
            if dim and dim not in valid_dims:
                result["failures"].append(
                    f"compute_sensitivity used invalid dimension: {dim!r}"
                )

    result["passed"] = len(result["failures"]) == 0
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test LLM planning ability for the tennis coach agent (dry_run mode)."
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print per-case details even for passing tests.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Output full results as a JSON array at the end.",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        metavar="ID",
        help="Run only the specified test case IDs (space-separated).",
    )
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logs.")
    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    all_cases = TEST_CASES + MULTI_STEP_TEST_CASES
    cases_to_run = all_cases
    if args.cases:
        id_set = set(args.cases)
        cases_to_run = [tc for tc in all_cases if tc["id"] in id_set]
        if not cases_to_run:
            print(f"No test cases matched IDs: {args.cases}")
            sys.exit(1)

    # Load valid dimensions once
    valid_dims = _get_valid_dimensions()

    results: list[dict] = []
    for tc in cases_to_run:
        print(f"  [{tc['id']}] ... ", end="", flush=True)
        if tc.get("mode") == "multi_step":
            res = evaluate_multi_step_case(tc, valid_dims)
        else:
            res = evaluate_test_case(tc, valid_dims)
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(status)

        if args.verbose or not res["passed"]:
            print(f"    question:  {tc['question']}")
            if tc.get("mode") == "multi_step":
                print(f"    tools:     {res.get('actual_tools', [])}")
                for call in res.get("actual_calls", []):
                    print(f"      -> {call['tool_name']}({json.dumps(call.get('arguments', {}), ensure_ascii=False)})")
            else:
                print(f"    expected:  {tc['expected_tool']}")
                actual_args_str = json.dumps(res["actual_arguments"]) if res["actual_arguments"] is not None else "---"
                print(f"    actual:    {res['actual_tool']}  args={actual_args_str}")
            for failure in res["failures"]:
                print(f"    FAILURE:   {failure}")

    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    print(f"\nResults: {passed}/{total} passed")

    if args.json_output:
        print(json.dumps(results, indent=2, ensure_ascii=False))

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# pytest-discoverable test functions
# ---------------------------------------------------------------------------

import pytest

_valid_dims = None

def _dims():
    global _valid_dims
    if _valid_dims is None:
        _valid_dims = _get_valid_dimensions()
    return _valid_dims


@pytest.mark.parametrize("tc", TEST_CASES, ids=lambda tc: tc["id"])
def test_single_step(tc):
    result = evaluate_test_case(tc, _dims())
    assert result["passed"], "; ".join(result["failures"])


@pytest.mark.parametrize("tc", MULTI_STEP_TEST_CASES, ids=lambda tc: tc["id"])
def test_multi_step(tc):
    result = evaluate_multi_step_case(tc, _dims())
    assert result["passed"], "; ".join(result["failures"])
