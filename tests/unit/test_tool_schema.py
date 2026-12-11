"""Tests for the Rosolver tool-schema reference and the prompt block.

The agent prompt used to list tool *names* only. An untrained model could
therefore not know that ``check_dimensions`` needs ``dims: {symbol: unit}``
or that ``formulate`` needs ``relations`` and ``target`` -- the tool schema
was never in the prompt. That is the same class of defect as the
``scale_audit`` / ``rank_candidates`` reachability problem already recorded
in §13.6.4.2 of ``docs/SECTION1_ADAPTER_NOTES.md``: the task was partly
un-answerable, not partly difficult.

These tests pin the schema to the corpus's own reference targets, so the
prompt cannot drift away from what the tools actually accept.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from rsrc.tools.schema import (  # noqa: E402
    ACTION_TOOL,
    canonical_schema_arguments,
    render_tool_schema_block,
    tool_schema,
)


def _corpus_reference_targets() -> dict[str, dict[str, Any]]:
    """The reference arguments of each action, from the curated test split."""
    from eval_adapter_section1 import load_split

    items = load_split(REPO_ROOT / "data/curated/sft.test.jsonl", ["tool_selection"], 52)
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        target = json.loads(
            next(m["content"] for m in item["messages"] if m["role"] == "assistant")
        )
        action = str(target["action"]).split(":")[0]
        if action not in out:
            out[action] = dict(target["arguments"])
    return out


def test_every_corpus_action_has_a_schema() -> None:
    """A tool the corpus can call must be described in the prompt."""
    targets = _corpus_reference_targets()
    missing = sorted(set(targets) - set(ACTION_TOOL))
    assert not missing, f"actions with no schema entry: {missing}"


def test_the_schema_accepts_the_corpus_reference_arguments() -> None:
    """Every argument the corpus uses must be a known argument of its tool.

    This is the guarantee that the prompt describes the tools the corpus
    actually calls -- not a hand-written approximation of them.
    """
    for action, arguments in _corpus_reference_targets().items():
        schema = tool_schema(action)
        known = set(schema["required"]) | set(schema["optional"])
        unknown = sorted(set(arguments) - known)
        assert not unknown, (
            f"{action}: corpus uses arguments the schema does not declare: {unknown}"
        )


def test_every_required_corpus_argument_is_declared_required_or_optional() -> None:
    """A corpus argument may be optional, but it must never be absent."""
    for action, arguments in _corpus_reference_targets().items():
        schema = tool_schema(action)
        known = set(schema["required"]) | set(schema["optional"])
        for name in arguments:
            assert name in known, f"{action}: argument '{name}' is not declared"


def test_the_schema_block_names_the_required_arguments() -> None:
    block = render_tool_schema_block(actions=["dimensional_analysis"])
    assert "rosolver_check_dimensions" in block
    assert "dims" in block
    assert "required: dims" in block


def test_the_schema_is_derived_from_rosolver_not_hand_written() -> None:
    """The prompt must describe the tools Rosolver actually dispatches.

    A hand-written copy of the schema is a second source of truth, and it
    goes stale: the first version of this module omitted `fixed_params`,
    so the model could not express "hold R at the gas constant" even
    though Rosolver supports it. Deriving the block from Rosolver's own
    catalogue makes that class of drift impossible.
    """
    from rosolver.mcp import tools as rtools

    specifications = {str(s["name"]): s for s in rtools.TOOL_SPECIFICATIONS}
    for action, tool in ACTION_TOOL.items():
        assert tool in specifications, f"{action}: {tool} is not a Rosolver tool"
        schema = tool_schema(action)
        properties = specifications[tool]["inputSchema"].get("properties") or {}
        required = list(specifications[tool]["inputSchema"].get("required") or [])
        assert schema["required"] == required
        assert set(schema["optional"]) == set(properties) - set(required)


def test_a_tool_that_backs_two_actions_is_described_once() -> None:
    """`rosolver_calibrate` backs both a fit and a ranking.

    Repeating its argument block twice would waste the context window
    without adding information.
    """
    block = render_tool_schema_block(actions=["calibration", "rank_candidates"])
    assert block.count("- rosolver_calibrate ") == 2
    # The argument block itself appears once, not once per action.
    assert block.count("    fixed_params (") == 1


def test_a_stale_enum_is_corrected_by_the_validator() -> None:
    """Rosolver's JSON Schema omits `nan` from `missing_policy`.

    The validator in `rosolver.data` accepts it. Telling the model that
    `nan` is invalid would make it avoid a policy the tool honours, so
    the validator's list wins.
    """
    block = render_tool_schema_block(actions=["calibration"])
    assert '"nan"' in block


def test_the_stiffness_diagnostic_is_a_verify_mode() -> None:
    """`stiffness_analysis` lives in `rosolver_verify`, not `simulate`.

    The corpus's own reference target carries `method: "stiffness"`,
    `rhs` and `state` -- `rosolver_verify`'s interface. Routing it to
    `rosolver_simulate` would send a call the tool cannot answer.
    """
    from eval_adapter_section1 import load_split

    items = load_split(REPO_ROOT / "data/curated/sft.test.jsonl", ["tool_selection"], 52)
    target = None
    for item in items:
        parsed = json.loads(
            next(m["content"] for m in item["messages"] if m["role"] == "assistant")
        )
        if parsed["action"] == "stiffness_analysis":
            target = parsed["arguments"]
            break
    assert target is not None, "the corpus has no stiffness_analysis target"
    schema = tool_schema("stiffness_analysis")
    assert schema["tool"] == "rosolver_verify"
    known = set(schema["required"]) | set(schema["optional"])
    assert set(target) <= known, f"unknown arguments: {sorted(set(target) - known)}"


def test_the_schema_block_fills_in_the_observation_reference() -> None:
    """The model cannot guess the observation path, so the prompt states it."""
    block = render_tool_schema_block(
        actions=["calibration"], observations_ref="public/observations/x.parquet"
    )
    assert '"$ref": "public/observations/x.parquet"' in block


def test_units_is_normalised_to_dims() -> None:
    """A model that copies the problem's schema calls it `units`."""
    out = canonical_schema_arguments(
        "dimensional_analysis",
        {"equation": "k = A*exp(-Ea/(R*T))", "units": {"k": "1/s", "T": "K"}},
    )
    assert out["dims"] == {"k": "1/s", "T": "K"}
    assert "units" not in out


def test_a_quantity_list_is_normalised_to_dims() -> None:
    """The model may describe the dimensions as a list of quantities."""
    out = canonical_schema_arguments(
        "dimensional_analysis",
        {
            "quantities": [
                {"symbol": "k", "unit": "1/s"},
                {"symbol": "T", "unit": "K"},
            ]
        },
    )
    assert out["dims"] == {"k": "1/s", "T": "K"}
    assert "quantities" not in out


def test_a_variable_list_is_normalised_to_dims() -> None:
    """The problem block's own `variables` shape is a common near-miss."""
    out = canonical_schema_arguments(
        "dimensional_analysis",
        {"variables": [{"name": "T", "unit": "K"}, {"name": "k", "unit": "1/s"}]},
    )
    assert out["dims"] == {"T": "K", "k": "1/s"}


def test_dependent_and_independent_variables_become_target_and_wrt() -> None:
    out = canonical_schema_arguments(
        "formulation",
        {
            "equation": "k = A*exp(-Ea/(R*T))",
            "independent_variable": "T",
            "dependent_variable": "k",
        },
    )
    assert out["target"] == "k"
    assert out["wrt"] == "T"


def test_a_prose_model_name_is_not_used_as_a_relation() -> None:
    """`"model": "Arrhenius rate law"` is a description, not a relation.

    A relation is an equation. Promoting a prose name would make the tool
    fail on a syntax error rather than on a substantive one.
    """
    out = canonical_schema_arguments(
        "formulation",
        {"model": "Arrhenius rate law", "dependent_variable": "k"},
    )
    assert "relations" not in out


def test_a_constant_map_becomes_a_fixed_parameter() -> None:
    """`constants: {"R": 8.314}` means "hold R at 8.314".

    The tool's `constants` is a list of names whose values come from
    `dims`; the value-carrying argument is `fixed_params`. A model that
    supplies the value -- the scientifically correct move, since R is a
    known constant -- must be able to express it.
    """
    out = canonical_schema_arguments(
        "calibration",
        {
            "equation": "k = A*exp(-Ea/(R*T))",
            "free_params": ["A", "Ea"],
            "constants": {"R": 8.314},
        },
    )
    assert out["fixed_params"] == {"R": 8.314}
    assert out["constants"] == ["R"]


def test_a_fixed_parameter_map_is_left_alone() -> None:
    out = canonical_schema_arguments(
        "calibration",
        {"equation": "k = A*exp(-Ea/(R*T))", "fixed_params": {"R": 8.314}},
    )
    assert out["fixed_params"] == {"R": 8.314}


def test_a_non_numeric_constant_is_not_fixed() -> None:
    """A name without a value cannot be a fixed parameter."""
    out = canonical_schema_arguments(
        "calibration",
        {"equation": "k = A*exp(-Ea/(R*T))", "constants": {"R": "a gas constant"}},
    )
    assert "fixed_params" not in out


def test_an_invalid_missing_policy_is_mapped_onto_a_real_one() -> None:
    """The model guessed `error`; the tool accepts raise/drop/nan/mask."""
    out = canonical_schema_arguments(
        "calibration",
        {"equation": "k = A*exp(-Ea/(R*T))", "missing_policy": "error"},
    )
    assert out["missing_policy"] == "raise"


def test_a_valid_missing_policy_is_left_alone() -> None:
    out = canonical_schema_arguments(
        "calibration",
        {"equation": "k = A*exp(-Ea/(R*T))", "missing_policy": "drop"},
    )
    assert out["missing_policy"] == "drop"


def test_an_equation_is_used_as_a_relation() -> None:
    out = canonical_schema_arguments(
        "formulation",
        {"equation": "k = A*exp(-Ea/(R*T))", "dependent_variable": "k"},
    )
    assert out["relations"] == ["k = A*exp(-Ea/(R*T))"]


def test_an_explicit_equation_is_rewritten_as_a_structural_relation() -> None:
    """Rosolver's `relations` are dependency statements, not equations.

    A model that writes the explicit law it wants to fit there is stating
    the law, not the dependency. The tool raises a parse error on
    "k = A*exp(-Ea/(R*T))" because its grammar is "target = fn(inputs)".
    """
    out = canonical_schema_arguments(
        "formulation",
        {"relations": ["k = A*exp(-Ea/(R*T))"], "target": "k", "wrt": "T"},
    )
    assert out["relations"] == ["k = f(A, Ea, R, T)"]


def test_a_function_name_is_not_mistaken_for_a_symbol() -> None:
    out = canonical_schema_arguments(
        "formulation",
        {"relations": ["k = A*exp(-Ea/(R*T))"], "target": "k"},
    )
    assert "exp" not in out["relations"][0]


def test_a_log_transformed_relation_keeps_its_symbol_as_the_target() -> None:
    """`ln(k) = ln(A) - Ea/(R*T)` names the same dependency as `k`.

    Rosolver's grammar takes a single symbol as the target, so the
    logarithm on the left has to be unwrapped. The model writes the
    linearised form because it is the right way to remove the
    identifiability degeneracy.
    """
    out = canonical_schema_arguments(
        "rank_candidates",
        {"relations": ["ln(k) = ln(A) - Ea/(R*T)"], "target": "k"},
    )
    assert out["relations"] == ["k = f(A, Ea, R, T)"]


def test_an_arrow_relation_becomes_a_structural_relation() -> None:
    """`k <- T` means "k depends on T"."""
    out = canonical_schema_arguments(
        "formulation",
        {"relations": ["k <- T"], "target": "k", "wrt": "T"},
    )
    assert out["relations"] == ["k = f(T)"]


def test_a_tilde_relation_becomes_a_structural_relation() -> None:
    """`k ~ A` means "k is proportional to A"."""
    out = canonical_schema_arguments(
        "rank_candidates",
        {"relations": ["k ~ A", "k ~ exp(-Ea/(R*T))"], "target": "k"},
    )
    assert out["relations"] == ["k = f(A)", "k = f(Ea, R, T)"]


def test_a_nested_bound_map_becomes_a_bound_pair() -> None:
    """The problem states bounds as `{"lower": ..., "upper": ...}`.

    The tool wants `symbol: [lower, upper]`. A mapping where a pair is
    expected raises `KeyError: 0`.
    """
    out = canonical_schema_arguments(
        "calibration",
        {
            "equation": "k = A*exp(-Ea/(R*T))",
            "bounds": {"A": {"lower": 100.0, "upper": 10000.0}},
        },
    )
    assert out["bounds"] == {"A": [100.0, 10000.0]}


def test_a_correct_bound_pair_is_left_alone() -> None:
    bounds = {"A": [100.0, 10000.0], "Ea": [1000.0, 10000.0]}
    out = canonical_schema_arguments(
        "calibration",
        {"equation": "k = A*exp(-Ea/(R*T))", "bounds": dict(bounds)},
    )
    assert out["bounds"] == bounds


def test_a_rate_identity_pair_gets_the_independent_variable() -> None:
    """The tool wants a triple; the model wrote a pair.

    The independent variable is already in the call as `wrt`, so the
    pair `(target, variable)` can be completed without guessing.
    """
    out = canonical_schema_arguments(
        "formulation",
        {
            "relations": ["k <- T"],
            "target": "k",
            "wrt": "T",
            "rate_identities": [["k", "C"]],
        },
    )
    assert out["rate_identities"] == [["k", "T", "C"]]


def test_a_rate_identity_with_an_expression_is_left_alone() -> None:
    """The tool's third slot must be a registered variable.

    Completing the pair would put an expression where a variable name
    belongs, and the tool would reject it as an invalid identifier. That
    is a model error, not a spelling, so it is left alone.
    """
    out = canonical_schema_arguments(
        "formulation",
        {
            "relations": ["k <- T"],
            "target": "k",
            "wrt": "T",
            "rate_identities": [["k", "A * exp(-Ea / (R * T))"]],
        },
    )
    assert out["rate_identities"] == [["k", "A * exp(-Ea / (R * T))"]]


def test_a_rate_identity_triple_is_left_alone() -> None:
    identities = [["k", "t", "-k*C"]]
    out = canonical_schema_arguments(
        "formulation",
        {"relations": ["C <- t"], "target": "C", "wrt": "t", "rate_identities": identities},
    )
    assert out["rate_identities"] == identities


def test_the_prompt_states_the_rate_identity_arity() -> None:
    """The JSON Schema gives no arity, so the prompt states it."""
    block = render_tool_schema_block(actions=["formulation"])
    assert "target, independent_variable, equation" in block


def test_a_structural_relation_is_left_alone() -> None:
    """The corpus's own target must survive the normalisation untouched."""
    reference = {
        "relations": ["k = f(T)"],
        "target": "k",
        "wrt": "T",
        "dims": {"k": "1/s", "T": "K"},
        "include_saturating": True,
    }
    out = canonical_schema_arguments("formulation", dict(reference))
    assert out == reference


def test_normalisation_leaves_a_correct_call_untouched() -> None:
    arguments = {
        "dims": {"k": "1/s"},
        "equation": "k = A*exp(-Ea/(R*T))",
    }
    out = canonical_schema_arguments("dimensional_analysis", dict(arguments))
    assert out == arguments


def test_normalisation_leaves_empty_arguments_alone() -> None:
    assert canonical_schema_arguments("calibration", {}) == {}


def test_the_prompt_offers_both_calibrate_modes() -> None:
    """`calibrate` backs two actions; the schema must describe both.

    A tool-name-to-action map that keeps only one of them would leave the
    other action's schema out of the prompt.
    """
    from eval_adapter_section1 import load_split
    from rsrc_agent_harness import _render_schema_for_item

    items = load_split(REPO_ROOT / "data/curated/sft.test.jsonl", ["tool_selection"], 52)
    block = _render_schema_for_item(items[0])
    assert "(action: calibration)" in block
    assert "(action: rank_candidates)" in block
    # The same tool, two modes.
    assert block.count("- rosolver_calibrate ") == 2


def test_the_schema_block_is_off_by_default_only_when_asked() -> None:
    """The schema is on by default; `--no-tool-schema` turns it off."""
    from eval_adapter_section1 import load_split
    from rsrc_agent_harness import rebuild_user_message

    items = load_split(REPO_ROOT / "data/curated/sft.test.jsonl", ["tool_selection"], 52)
    with_schema = rebuild_user_message(items[0], [], include_tool_schema=True)
    without = rebuild_user_message(items[0], [], include_tool_schema=False)
    assert "Tool schemas:" in with_schema
    assert "Tool schemas:" not in without


# --- parsing a call whose action is named outside the JSON ----------------


def test_arguments_beside_the_action_are_kept() -> None:
    """A model shown the schema writes the arguments beside the action.

    ``{"action": "dimensional_analysis", "dims": {...}}`` -- the arguments
    are at the top level, not nested under "arguments". Dropping them would
    turn a correct call into an empty one.
    """
    from rsrc_agent_harness import parse_tool_call

    text = json.dumps(
        {
            "action": "dimensional_analysis",
            "equation": "k = A*exp(-Ea/(R*T))",
            "dims": {"k": "1/s", "T": "K"},
        }
    )
    call = parse_tool_call(text)
    assert call is not None
    assert call.action == "dimensional_analysis"
    assert call.arguments["dims"] == {"k": "1/s", "T": "K"}
    assert call.arguments["equation"] == "k = A*exp(-Ea/(R*T))"


def test_a_tool_name_in_a_heading_is_recognised() -> None:
    """``**check_dimensions** (action: `dimensional_analysis`)`` plus a JSON
    argument block: the action is in the prose, the arguments in the JSON.
    """
    from rsrc_agent_harness import parse_tool_call

    text = (
        "Rosolver tool call:\n\n"
        "**check_dimensions** (action: `dimensional_analysis`)\n\n"
        "```json\n"
        '{"equation": "k = A*exp(-Ea/(R*T))", "dims": {"k": "1/s", "T": "K"}}\n'
        "```\n"
    )
    call = parse_tool_call(text)
    assert call is not None
    assert call.action == "dimensional_analysis"
    assert call.arguments["dims"] == {"k": "1/s", "T": "K"}


def test_a_prose_action_pattern_matches_a_heading() -> None:
    from eval_adapter_section1 import predicted_action

    text = "**check_dimensions** (action: `dimensional_analysis`)"
    assert predicted_action(text) == "check_dimensions"


def test_a_prose_plan_names_the_next_action() -> None:
    """The 1.5B base model answers with a plan, not a call.

    It writes "1. **Check Dimensions**: ..." and then reasons in LaTeX.
    The first plan item is the next action, so the pattern recognises it
    and the alias map canonicalises the spaced spelling.
    """
    from eval_adapter_section1 import canonical_action, predicted_action

    text = (
        "To recover the parameters, we need to follow these steps:\n\n"
        "1. **Check Dimensions**: Verify that the dimensions are consistent.\n"
        "2. **Formulate Equations**: Derive the closed-form equations.\n"
        "3. **Calibrate Parameters**: Use the data to calibrate.\n"
    )
    predicted = predicted_action(text)
    assert predicted is not None
    assert canonical_action(predicted) == "dimensional_analysis"


def test_an_explicit_equation_in_relations_is_copied_into_equation() -> None:
    """A single-equation calibration needs `equation`.

    `rosolver_calibrate` in mode "single" reads `equation` and fits it; a
    call without one falls through to the model-file branch and fails with
    "Provide one of 'model_yaml', ...". The model wrote the equation in
    `relations`, so it is *copied* across -- never moved, and the
    structural `relations` are left as the model wrote them.
    """
    out = canonical_schema_arguments(
        "calibration",
        {
            "mode": "single",
            "relations": ["k = A * exp(-Ea / (R * T))"],
            "free_params": ["A", "Ea"],
            "target": "k",
        },
    )
    assert out["equation"] == "k = A * exp(-Ea / (R * T))"
    # The structural form is what `relations` means to Rosolver; the
    # explicit equation is preserved in `equation`.
    assert out["relations"] == ["k = f(A, Ea, R, T)"]


def test_an_explicit_equation_argument_is_not_moved_into_relations() -> None:
    """`equation` stays where the tool reads it."""
    out = canonical_schema_arguments(
        "calibration",
        {
            "mode": "single",
            "equation": "k = A * exp(-Ea / (R * T))",
            "free_params": ["A", "Ea"],
        },
    )
    assert out["equation"] == "k = A * exp(-Ea / (R * T))"


def test_the_prompt_states_what_the_equation_argument_is() -> None:
    """The schema listed `equation` with no explanation."""
    block = render_tool_schema_block(actions=["calibration"])
    assert "the law to fit" in block
    assert "without it the call has nothing" in block


def test_the_prompt_states_the_registered_equation_templates() -> None:
    """`templates` is typed as a free string array but resolved at runtime.

    A model that writes `templates: ["arrhenius"]` gets
    `KeyError: "Unknown equation template 'arrhenius'"` -- Rosolver has no
    Arrhenius template at all. The enumeration in the prompt is read from
    the registry, so it cannot drift.
    """
    from rsrc.tools.schema import _registered_template_names

    names = _registered_template_names()
    assert names, "the template registry should not be empty"
    assert "arrhenius" not in names

    block = render_tool_schema_block(actions=["formulation"])
    assert "templates" in block
    for name in names:
        assert f'"{name}"' in block


def test_the_prompt_states_the_ode_rhs_and_y0_shapes() -> None:
    """`solver: "ode"` requires both `rhs` and `y0` mappings.

    The schema typed both as bare `object` with no shape, so a model
    supplied `y0` and omitted `rhs` and got
    `MCPToolError: solver='ode' requires 'rhs' and 'y0' mappings.`
    """
    block = render_tool_schema_block(actions=["simulation"])
    assert "rhs" in block
    assert "y0" in block
    assert "derivative expression" in block
    assert "initial value" in block
    assert "-k*C" in block


def test_the_prompt_states_the_output_format() -> None:
    """The schema says what a call looks like; the format says the reply IS one."""
    from rsrc_agent_harness import OUTPUT_FORMAT_INSTRUCTION, rebuild_user_message

    assert "ONE tool call" in OUTPUT_FORMAT_INSTRUCTION
    assert "Do not write a plan" in OUTPUT_FORMAT_INSTRUCTION

    item = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Problem:\n"
                    '{"available_tools": ["check_dimensions"], "variables": []}\n\n'
                    "Actions already taken:\n[]\n"
                ),
            }
        ]
    }
    prompt = rebuild_user_message(item, [])
    assert "Reply format:" in prompt
    assert '"action"' in prompt


def test_empty_optional_arguments_are_dropped() -> None:
    """A model that fills in every schema field with a placeholder.

    The 1.5B base model emits `"data_path": ""`, `"dataset_name": ""`,
    `"sigma_y": []`, `"weights": []` and so on. Rosolver checks for
    `None`, and `[]` is not `None`, so two empty placeholders are enough
    to make a well-formed call fail with "Provide either `weights` or
    `sigma_y`, not both".
    """
    out = canonical_schema_arguments(
        "calibration",
        {
            "mode": "single",
            "equation": "k = A * exp(-Ea / (R * T))",
            "free_params": ["A", "Ea"],
            "data_path": "",
            "dataset_name": "",
            "sigma_y": [],
            "weights": [],
            "project_dir": "",
        },
    )
    assert "data_path" not in out
    assert "dataset_name" not in out
    assert "project_dir" not in out
    assert "sigma_y" not in out
    assert "weights" not in out
    # The meaningful arguments survive.
    assert out["free_params"] == ["A", "Ea"]
    assert out["equation"] == "k = A * exp(-Ea / (R * T))"


def test_an_empty_free_params_is_not_dropped() -> None:
    """`free_params: []` is a statement, not a placeholder."""
    out = canonical_schema_arguments(
        "calibration", {"equation": "k = c", "free_params": [], "constants": []}
    )
    assert out["free_params"] == []
    assert out["constants"] == []


def test_both_members_of_an_exclusive_pair_are_left_when_both_carry_values() -> None:
    """A genuine mistake is the tool's error to report, not the harness's."""
    out = canonical_schema_arguments(
        "calibration",
        {"equation": "k = c", "weights": [1.0, 2.0], "sigma_y": [0.1, 0.2]},
    )
    assert out["weights"] == [1.0, 2.0]
    assert out["sigma_y"] == [0.1, 0.2]


def test_one_member_of_an_exclusive_pair_survives() -> None:
    out = canonical_schema_arguments(
        "calibration",
        {"equation": "k = c", "weights": [1.0, 2.0], "sigma_y": []},
    )
    assert out["weights"] == [1.0, 2.0]
    assert "sigma_y" not in out


def test_a_prose_action_pattern_matches_next_call_without_the_word_tool() -> None:
    """``Next call: `rosolver_formulate``` names the tool.

    The word "tool" is often omitted from the lead-in, and the JSON
    block that follows carries only the arguments.
    """
    from eval_adapter_section1 import predicted_action

    text = "Next call: `rosolver_formulate`\n\n```json\n{\"target\": \"k\"}\n```"
    assert predicted_action(text) == "rosolver_formulate"


def test_a_prose_action_with_a_json_block_keeps_its_arguments() -> None:
    from rsrc_agent_harness import parse_tool_call

    text = (
        "Next call: `rosolver_formulate`\n\n"
        "```json\n"
        '{\n  "relations": ["k = A * exp(-Ea / (R * T))"],\n'
        '  "target": "k",\n  "wrt": "T"\n}\n'
        "```\n"
    )
    call = parse_tool_call(text)
    assert call is not None
    assert call.action == "formulation"
    assert call.arguments["target"] == "k"
    assert call.arguments["wrt"] == "T"


def test_a_function_calling_name_key_is_recognised() -> None:
    """``{"name": ..., "arguments": {...}}`` is the standard tool-call shape.

    MCP tool invocations and the OpenAI function schema both use `name`.
    Refusing to read it would be a parser defect, not a model failure.
    """
    from rsrc_agent_harness import parse_tool_call

    text = json.dumps(
        {
            "name": "rosolver_calibrate",
            "arguments": {
                "mode": "single",
                "equation": "k = A*exp(-Ea/(R*T))",
                "free_params": ["A", "Ea"],
            },
        }
    )
    call = parse_tool_call(text)
    assert call is not None
    assert call.action == "calibration"
    assert call.arguments["free_params"] == ["A", "Ea"]


def test_a_rank_candidates_mode_is_recognised() -> None:
    """`rosolver_calibrate` with `mode: "rank_candidates"` is a ranking."""
    from rsrc_agent_harness import parse_tool_call

    text = json.dumps(
        {
            "tool": "rosolver_calibrate",
            "arguments": {"mode": "rank_candidates", "target": "k"},
        }
    )
    call = parse_tool_call(text)
    assert call is not None
    assert call.action == "rank_candidates"


def test_a_stiffness_mode_is_recognised() -> None:
    """`rosolver_verify` with `method: "stiffness"` is the diagnostic."""
    from rsrc_agent_harness import parse_tool_call

    text = json.dumps(
        {
            "tool": "rosolver_verify",
            "arguments": {"method": "stiffness", "rhs": {"C": "-k*C"}},
        }
    )
    call = parse_tool_call(text)
    assert call is not None
    assert call.action == "stiffness_analysis"


def test_an_observation_path_is_resolved_to_a_readable_table() -> None:
    """A `data_path` the model wrote must resolve like a `$ref` does.

    The schema block names `data_path`, so the model uses it. The value it
    writes is the repository-relative reference the prompt states, which
    points at a parquet file the tool cannot open.
    """
    from rsrc_agent_harness import AgentHarness

    harness = AgentHarness(REPO_ROOT / "data")
    resolved = harness.resolve_data_arguments(
        {"data_path": "public/observations/rsrc-exp-b174f9e7718a.parquet"}
    )
    assert "data_path" in resolved
    assert resolved["data_path"].endswith(".csv")
    assert Path(resolved["data_path"]).exists()


def test_an_observation_reference_is_resolved_to_a_readable_table() -> None:
    from rsrc_agent_harness import AgentHarness

    harness = AgentHarness(REPO_ROOT / "data")
    resolved = harness.resolve_data_arguments(
        {"data": {"$ref": "public/observations/rsrc-exp-b174f9e7718a.parquet"}}
    )
    assert resolved["data_path"].endswith(".csv")
    assert Path(resolved["data_path"]).exists()
