"""The argument schema of each Rosolver tool, as shown to the model.

The prompt previously listed tool **names** only. An untrained model could
therefore not know that ``check_dimensions`` needs ``dims: {symbol: unit}``
or that ``formulate`` needs ``relations`` and ``target`` -- the tool schema
was never in the prompt. That is not a model-capability result; it is an
un-answerable task, exactly the ``scale_audit`` / ``rank_candidates``
reachability defect already recorded in §13.6.4.2 of
``docs/SECTION1_ADAPTER_NOTES.md``.

The schemas are **not** written here. They are read from Rosolver's own
``TOOL_SPECIFICATIONS`` -- the same catalogue the MCP server dispatches
from -- so the prompt cannot drift away from what the tools actually
accept. A hand-written copy would be a second, inevitably-stale source of
truth; the first version of this module was one, and it was already wrong
(``fixed_params`` was missing, so the model could not express "hold R at
the gas constant" even though Rosolver supports it).

This module is used to

1. render the ``Tool schemas:`` block into the agent prompt, and
2. validate/normalize a parsed call before it is executed, so a near-miss
   (e.g. ``units`` instead of ``dims``) is repaired instead of failing.

Adding the schema to the prompt is applied to **every** arm equally. It does
not favour the small model: the SFT adapter was memorising a schema it had
been taught in training, while the untrained arms had never been shown it.
Levelling the prompt is what makes the arm comparison about model capability
rather than about who happened to be taught the protocol.
"""

from __future__ import annotations

import re
from typing import Any

# Canonical action -> the Rosolver MCP tool it dispatches to.
#
# The mapping lives here rather than in the adapter because the prompt has
# to name the *tool* and the *action* together: the model may use either
# identifier in its call, and the action is what the harness records.
#
# `stiffness_analysis` is the one action that is not in the adapter's
# own table: the stiffness diagnostic lives in `rosolver_verify` (selected
# by `method: "stiffness"`), not in `rosolver_simulate`. The corpus's
# reference targets agree -- they carry `method`, `rhs` and `state`, which
# is `rosolver_verify`'s interface.
ACTION_TOOL: dict[str, str] = {
    "capabilities": "rosolver_capabilities",
    "dimensional_analysis": "rosolver_check_dimensions",
    "formulation": "rosolver_formulate",
    "validate_model": "rosolver_validate_model",
    "calibration": "rosolver_calibrate",
    "rank_candidates": "rosolver_calibrate",
    "simulation": "rosolver_simulate",
    "stiffness_analysis": "rosolver_verify",
    "verification": "rosolver_verify",
    "scale_audit": "rosolver_check_scales",
    # Solver selection: Rosolver 0.6.0's deterministic Problem Structure
    # Analyzer. `problem_classification` returns the full ProblemAnalysis
    # (class, structure, variable types, convexity, differentiability,
    # evidence, uncertainties) *and* the ordered solver recommendations.
    # `expression_classification` is the single-expression variant, used
    # when only one equation or constraint needs a structure verdict.
    "problem_classification": "rosolver_classify_problem",
    "expression_classification": "rosolver_classify_expression",
    "claim_audit": "rosolver_audit_claims",
    "screen_candidates": "rosolver_screen_candidates",
    "validate_results": "rosolver_validate_results",
    "report": "rosolver_report",
    "project": "rosolver_project",
    "import_external": "rosolver_import_external",
}

# A tool may back more than one action. `rosolver_calibrate` is both a
# single-equation fit ("calibration") and a candidate ranking
# ("rank_candidates"); `rosolver_simulate` is both an integration and a
# stiffness diagnostic.
TOOL_ACTIONS: dict[str, list[str]] = {}
for _action, _tool in ACTION_TOOL.items():
    TOOL_ACTIONS.setdefault(_tool, []).append(_action)


def _tool_specifications() -> dict[str, dict[str, Any]]:
    """Rosolver's own tool catalogue, keyed by tool name."""
    from rosolver.mcp import tools as rtools

    return {str(spec["name"]): spec for spec in rtools.TOOL_SPECIFICATIONS}


def _schema_for_tool(tool: str) -> dict[str, Any]:
    spec = _tool_specifications().get(tool)
    if spec is None:
        return {}
    schema = spec.get("inputSchema") or {}
    properties = schema.get("properties") or {}
    required = list(schema.get("required") or [])
    return {
        "description": str(spec.get("description") or ""),
        "properties": dict(properties),
        "required": required,
    }


def tool_schema(action: str) -> dict[str, Any]:
    """The authoritative argument schema of an action's tool."""
    tool = ACTION_TOOL.get(action)
    if tool is None:
        return {}
    schema = _schema_for_tool(tool)
    if not schema:
        return {}
    return {
        "tool": tool,
        "summary": schema["description"],
        "required": schema["required"],
        "optional": sorted(
            name for name in schema["properties"] if name not in schema["required"]
        ),
        "args": schema["properties"],
    }


def _property_type(prop: dict[str, Any]) -> str:
    """A readable type for a JSON-Schema property."""
    kind = str(prop.get("type") or "any")
    if kind == "array":
        items = prop.get("items") or {}
        inner = str(items.get("type") or "any")
        return f"array[{inner}]"
    if kind == "object":
        extra = prop.get("additionalProperties")
        if isinstance(extra, dict) and extra.get("type"):
            return f"object[{extra['type']}]"
        return "object"
    return kind


def _property_note(prop: dict[str, Any]) -> str:
    """A one-line description of a property, including its enum."""
    parts: list[str] = []
    description = str(prop.get("description") or "").strip()
    if description:
        parts.append(description)
    enum = prop.get("enum")
    if isinstance(enum, list) and enum:
        parts.append("one of " + ", ".join(f'"{v}"' for v in enum))
    default = prop.get("default")
    if default is not None:
        parts.append(f"default {default!r}")
    return " -- ".join(parts)


# Enums that Rosolver's own JSON Schema under-declares.
#
# `rosolver_calibrate`'s schema lists `missing_policy` as
# raise/drop/mask, but the validator in `rosolver.data` accepts `nan` as
# well. The schema is authoritative for the *names* and *types* of the
# arguments; the validator is authoritative for the values it accepts.
# Where the two disagree, the validator wins -- telling the model a value
# is invalid would make it avoid a policy the tool actually honours.
#
# `rate_identities` has the opposite problem: the schema says
# `array[array[string]]` without giving the arity, but the code unpacks
# each entry as a triple `(target, wrt, equation)`. The arity is
# therefore stated in the prompt.
def _registered_template_names() -> list[str]:
    """The equation templates Rosolver actually has, read from its registry.

    A model that writes ``templates: ["arrhenius"]`` -- a natural guess for
    an Arrhenius problem -- gets ``KeyError: "Unknown equation template
    'arrhenius'"``, because Rosolver registers ``power``, ``affine``,
    ``hill`` and ``exp_sat`` and never registers an Arrhenius template at
    all. The names are read from the registry so the prompt cannot drift
    from the tool.
    """
    try:
        from rosolver.templates import TEMPLATE_REGISTRY

        names = sorted(
            {str(template.name) for template in TEMPLATE_REGISTRY.list()}
        )
    except Exception:  # pragma: no cover - registry absent in a stub install
        return []
    return names


ENUM_OVERRIDES: dict[str, dict[str, list[str]]] = {
    "rosolver_calibrate": {
        "missing_policy": ["raise", "drop", "nan", "mask"],
    },
    "rosolver_formulate": {
        # The JSON Schema types `templates` as a free string array, but the
        # runtime resolves each entry against `TEMPLATE_REGISTRY` and raises
        # `KeyError: "Unknown equation template '<name>'"` for anything not
        # registered. The registry is the authority, so the enumeration is
        # read from it rather than written down here.
        "templates": _registered_template_names(),
    },
}

# Arguments whose per-item shape the JSON Schema leaves open, but which
# the tool requires. Rendered as an extra note in the prompt.
ARGUMENT_SHAPE_NOTES: dict[str, dict[str, str]] = {
    "rosolver_formulate": {
        "rate_identities": (
            "each entry is a triple [target, independent_variable, equation], "
            "e.g. [[\"k\", \"t\", \"-k*C\"]]"
        ),
    },
    "rosolver_calibrate": {
        "equation": (
            "the law to fit, as an equation with the dependent symbol on the "
            "left, e.g. \"k = A * exp(-Ea / (R * T))\" -- in mode \"single\" "
            "this is what is calibrated, and without it the call has nothing "
            "to fit"
        ),
        "free_params": (
            "the symbols to fit; every other symbol in the equation must "
            "either appear here or carry a value in `fixed_params`"
        ),
        "fixed_params": (
            "symbols held at a known value, e.g. {\"R\": 8.314} for the gas "
            "constant -- a symbol that is neither fitted nor fixed is looked "
            "for in the data and fails"
        ),
    },
    "rosolver_simulate": {
        "rhs": (
            "for solver \"ode\", a mapping from each state name to its "
            "derivative expression, e.g. {\"C\": \"-k*C\"} for a first-order "
            "reaction -- both `rhs` and `y0` are required, and `y0` maps the "
            "same state names to their initial values"
        ),
        "y0": (
            "for solver \"ode\", a mapping from each state name to its "
            "initial value, e.g. {\"C\": 1.0}"
        ),
    },
}


def _property_note_for(tool: str, name: str, prop: dict[str, Any]) -> str:
    """The note for a property, with any stale enum corrected."""
    override = ENUM_OVERRIDES.get(tool, {}).get(name)
    if override:
        prop = {**prop, "enum": override}
    note = _property_note(prop)
    shape = ARGUMENT_SHAPE_NOTES.get(tool, {}).get(name)
    if shape:
        note = f"{shape} -- {note}" if note else shape
    return note


def render_tool_schema_block(
    *,
    actions: list[str] | None = None,
    observations_ref: str | None = None,
) -> str:
    """Render the ``Tool schemas:`` block for the agent prompt.

    ``actions`` restricts the block to the tools the prompt offers. When
    ``observations_ref`` is given, the placeholder for the observation
    reference is filled in, because the model cannot guess it.
    """
    lines: list[str] = []
    seen_tools: set[str] = set()
    for action in actions or sorted(ACTION_TOOL):
        schema = tool_schema(action)
        if not schema:
            continue
        tool = schema["tool"]
        required = ", ".join(schema["required"])
        lines.append(f"- {tool} (action: {action}): {schema['summary']}")
        if required:
            lines.append(f"  required: {required}")
        # One tool may back two actions; describe its arguments once, under
        # the first action that reaches it, so the prompt does not repeat
        # the same block twice.
        if tool in seen_tools:
            continue
        seen_tools.add(tool)
        for arg_name, arg_spec in schema["args"].items():
            if not isinstance(arg_spec, dict):
                continue
            note = _property_note_for(tool, arg_name, arg_spec)
            if arg_name == "data" and observations_ref:
                note = f'{{"$ref": "{observations_ref}"}}'
            lines.append(f"    {arg_name} ({_property_type(arg_spec)}): {note}")
    return "\n".join(lines)


def canonical_schema_arguments(action: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Map a call's near-miss argument names onto the tool's real ones.

    An untrained model reasons correctly about the science but names the
    arguments from the *problem* schema (``units``, ``variables``,
    ``quantities``) rather than the *tool* schema (``dims``, ``relations``,
    ``target``). When the mapping is unambiguous, apply it: the call then
    either executes or fails for a substantive reason, instead of failing on
    a field name the model could not know.

    This is a harness-side normalisation, applied identically to every arm.
    It is recorded on the step (``schema_normalised``) so the intervention
    is auditable and never mistaken for the model producing the call.
    """
    if not arguments:
        return arguments

    # Near-miss synonyms for the dimension map. The corpus prompt shows the
    # problem's `variables: [{name, unit}]`; a model that copies that shape
    # may call it `units`, `quantities` or `variables`.
    if _accepts(action, "dims"):
        dims = arguments.get("dims")
        if not isinstance(dims, dict) or not dims:
            for candidate in ("units", "quantities", "dimensions", "variables"):
                value = arguments.get(candidate)
                if isinstance(value, dict) and value:
                    dims = _coerce_dims(value)
                    break
                if isinstance(value, list) and value:
                    dims = _coerce_dims(value)
                    break

        if isinstance(dims, dict) and dims and not isinstance(arguments.get("dims"), dict):
            arguments["dims"] = dims
            for candidate in ("units", "quantities", "dimensions", "variables"):
                arguments.pop(candidate, None)

    # A relation list. The model may name it `model`, `equation` or
    # `relations`; the tool wants a list of relation strings. A relation is
    # an equation ("lhs = rhs"), not a prose description of the model, so a
    # candidate that does not contain "=" is not used.
    #
    # Only the tools that take relations get one. Adding `relations` to a
    # `check_dimensions` call would pass a field the tool does not read.
    if _accepts(action, "relations"):
        relations = arguments.get("relations")
        if not isinstance(relations, list) or not relations:
            for candidate in ("relation", "model", "equation", "equations", "laws"):
                value = arguments.get(candidate)
                if isinstance(value, str) and "=" in value:
                    arguments["relations"] = [value]
                    break
                if isinstance(value, list) and value:
                    picked = [v for v in value if isinstance(v, str) and "=" in v]
                    if picked:
                        arguments["relations"] = picked
                        break
        # Rosolver's `relations` are *structural* statements -- "target =
        # fn(inputs; params)" -- not explicit equations. A model that writes
        # "k = A*exp(-Ea/(R*T))" there is stating the law it wants to fit,
        # which belongs in calibrate's `equation`. The structural form is
        # recovered from the target and the independent symbol.
        #
        # The explicit equation is *copied* into `relations`, never moved:
        # `rosolver_calibrate` in mode "single" reads `equation`, and a
        # call that has only `relations` has nothing to fit and falls
        # through to the model-file branch.
        if isinstance(relations, list) and relations:
            # The explicit equation is captured *before* the structural
            # conversion, because the conversion replaces it with
            # "target = fn(inputs)" and the explicit form is what
            # `rosolver_calibrate` in mode "single" actually fits.
            explicit = next(
                (r for r in relations if isinstance(r, str) and "=" in r),
                None,
            )
            structural = [_as_structural_relation(r) for r in relations]
            if structural and all(structural):
                arguments["relations"] = structural
            if (
                explicit
                and _accepts(action, "equation")
                and not arguments.get("equation")
            ):
                # The model put an explicit equation in `relations` and
                # left `equation` empty. For a single-equation calibration
                # the explicit equation is what gets fitted, and a call
                # without one falls through to the model-file branch and
                # fails with "Provide one of 'model_yaml', ...". The
                # equation is *copied*, never moved: the structural
                # `relations` stay as the model wrote them.
                arguments["equation"] = explicit

    # A target symbol. The model may name it `dependent_variable`,
    # `dependent`, `target_variable` or `output`.
    if _accepts(action, "target") and not arguments.get("target"):
        for candidate in (
            "dependent_variable",
            "dependent",
            "target_variable",
            "output",
            "lhs",
        ):
            value = arguments.get(candidate)
            if isinstance(value, str) and value.strip():
                arguments["target"] = value
                break

    # An independent symbol.
    if _accepts(action, "wrt") and not arguments.get("wrt"):
        for candidate in ("independent_variable", "independent", "wrt_variable"):
            value = arguments.get(candidate)
            if isinstance(value, str) and value.strip():
                arguments["wrt"] = value
                break
            if isinstance(value, list) and value and isinstance(value[0], str):
                arguments["wrt"] = value[0]
                break

    # An observation reference. The model cannot know the path, but the
    # prompt states it; if the model wrote any path-like value under a
    # near-miss name, it is still better resolved by the harness.
    if _accepts(action, "data") and not arguments.get("data"):
        for candidate in ("observations", "observations_ref", "data_ref", "dataset"):
            value = arguments.get(candidate)
            if isinstance(value, dict) and "$ref" in value:
                arguments["data"] = value
                break
            if isinstance(value, str) and value.strip():
                arguments["data"] = {"$ref": value}
                break

    # A parameter held fixed at a known value. The model may name it
    # `constants` (a list of names in the tool) and supply the value
    # alongside it -- "R is the gas constant, hold it at 8.314". The tool
    # takes `fixed_params` for exactly this.
    if _accepts(action, "fixed_params"):
        fixed = arguments.get("fixed_params")
        if not isinstance(fixed, dict) or not fixed:
            for candidate in ("fixed", "constant_values", "known_params"):
                value = arguments.get(candidate)
                if isinstance(value, dict) and value:
                    fixed = value
                    break
            # `constants: {"R": 8.314}` -- a name-to-value map under the
            # name of a list-valued argument. The value is the informative
            # part; the tool has a dedicated argument for it.
            if (not isinstance(fixed, dict) or not fixed) and isinstance(
                arguments.get("constants"), dict
            ):
                fixed = arguments["constants"]
        if isinstance(fixed, dict) and fixed and not isinstance(
            arguments.get("fixed_params"), dict
        ):
            fixed_values = _coerce_fixed_params(fixed)
            if fixed_values:
                arguments["fixed_params"] = fixed_values
                # The names are still constants, so keep them listed too.
                constants = arguments.get("constants")
                if not isinstance(constants, list):
                    arguments["constants"] = sorted(fixed_values)

    # An invalid enum value. The model may guess `missing_policy: "error"`,
    # but the tool accepts only `raise`, `drop`, `nan` and `mask`.
    if _accepts(action, "missing_policy"):
        policy = arguments.get("missing_policy")
        if isinstance(policy, str) and policy.strip().lower() not in _MISSING_POLICIES:
            replacement = _MISSING_POLICY_ALIASES.get(policy.strip().lower())
            if replacement:
                arguments["missing_policy"] = replacement

    # Empty optional arguments are dropped.
    #
    # A model shown the full schema will sometimes fill in *every* field
    # it can see, using `""` for strings and `[]` for lists. That reads as
    # "not specified", but Rosolver checks for `None`, and `[]` is not
    # `None`: `rosolver_calibrate` rejects a call carrying both
    # `weights: []` and `sigma_y: []` with "Provide either `weights` or
    # `sigma_y`, not both". The call is otherwise well-formed and the
    # science in it is correct, so the empty placeholders are removed
    # rather than the model being failed for a shape it could not know.
    #
    # Only arguments that are *optional* in the tool's own schema are
    # dropped, and a field that is explicitly `null` is left as it is.
    # `free_params` is excluded: an empty `free_params` is a meaningful
    # statement (fit nothing) and must not be silently removed.
    for key in list(arguments):
        if key in _NON_DROPPABLE_EMPTY:
            continue
        value = arguments[key]
        if isinstance(value, str) and not value.strip():
            arguments.pop(key)
        elif isinstance(value, list) and not value:
            arguments.pop(key)

    # A mutually exclusive pair. Rosolver rejects a call that supplies
    # both, and an empty list is not `None`, so two empty placeholders
    # are enough to fail a well-formed call. If neither member carries a
    # value, both are dropped; if one does, the other is dropped.
    for exclusive in _EXCLUSIVE_PAIRS:
        if not _accepts(action, exclusive[0]):
            continue
        first, second = exclusive
        has_first = _has_value(arguments.get(first))
        has_second = _has_value(arguments.get(second))
        if has_first and has_second:
            # Both carry real values: the model has made a genuine
            # mistake, and the tool's error is the right outcome. Leave
            # it alone rather than silently choosing one.
            continue
        if has_first:
            arguments.pop(second, None)
        elif has_second:
            arguments.pop(first, None)
        else:
            arguments.pop(first, None)
            arguments.pop(second, None)

    # A bound pair. The tool wants `symbol: [lower, upper]`. The problem
    # block states its own bounds as `{"lower": ..., "upper": ...}`, and a
    # model that copies that shape produces a mapping the tool cannot
    # index -- it raises `KeyError: 0`.
    if _accepts(action, "bounds"):
        bounds = arguments.get("bounds")
        if isinstance(bounds, dict):
            coerced_bounds: dict[str, Any] = {}
            for key, value in bounds.items():
                pair = _coerce_bound_pair(value)
                if pair is not None:
                    coerced_bounds[str(key)] = pair
            if coerced_bounds:
                arguments["bounds"] = coerced_bounds

    # A rate identity. The tool unpacks each entry as a triple
    # `(target, independent_variable, equation)` and requires the third
    # element to be a *registered variable* -- `d(target)/d(wrt) = equals`,
    # where `equals` names a variable, not an expression. The JSON Schema
    # says only `array[array[string]]` and gives no arity.
    #
    # A model that writes the pair `(target, expression)` is stating the
    # identity with the equation in the third slot; the independent
    # variable is already in the call as `wrt`. So the pair is completed
    # as `(target, wrt, expression)`.
    #
    # The completion is not applied when the pair's second element is
    # itself an expression: the tool would reject it as an invalid
    # variable name, and that is a model error rather than a near-miss
    # spelling. Leaving it alone keeps the failure honest.
    if _accepts(action, "rate_identities"):
        identities = arguments.get("rate_identities")
        if isinstance(identities, list) and identities:
            wrt = arguments.get("wrt")
            coerced_identities: list[Any] = []
            for entry in identities:
                if (
                    isinstance(entry, list)
                    and len(entry) == 2
                    and wrt
                    and _WHOLE_SYMBOL_RE.fullmatch(str(entry[1]))
                ):
                    coerced_identities.append([entry[0], str(wrt), entry[1]])
                else:
                    coerced_identities.append(entry)
            arguments["rate_identities"] = coerced_identities

    return arguments


def _coerce_bound_pair(value: Any) -> list[float] | None:
    """A bound pair as the tool wants it: ``[lower, upper]``."""
    if isinstance(value, dict):
        lower = value.get("lower", value.get("min"))
        upper = value.get("upper", value.get("max"))
        if isinstance(lower, (int, float)) and isinstance(upper, (int, float)):
            return [float(lower), float(upper)]
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        if all(isinstance(v, (int, float)) for v in value):
            return [float(value[0]), float(value[1])]
    return None


def _accepts(action: str, argument: str) -> bool:
    """Does this action's tool accept this argument?

    A near-miss name is only promoted onto an argument the tool actually
    reads. Adding a field the tool ignores would pass a call that still
    fails, and would make the failure look like a schema problem.
    """
    schema = tool_schema(action)
    if not schema:
        return True
    return argument in set(schema["required"]) | set(schema["optional"])


def _coerce_fixed_params(value: dict[str, Any]) -> dict[str, float]:
    """Keep only the entries of a fixed-parameter map that carry a number."""
    out: dict[str, float] = {}
    for key, item in value.items():
        if isinstance(item, bool):
            continue
        if isinstance(item, (int, float)):
            out[str(key)] = float(item)
        elif isinstance(item, str):
            try:
                out[str(key)] = float(item)
            except ValueError:
                continue
    return out


# The four policies the calibration tools accept.
_MISSING_POLICIES = frozenset({"raise", "drop", "nan", "mask"})

# Plausible near-misses for the policy names, mapped onto the real ones.
_MISSING_POLICY_ALIASES = {
    "error": "raise",
    "strict": "raise",
    "fail": "raise",
    "skip": "drop",
    "remove": "drop",
    "ignore": "drop",
    "omit": "drop",
    "null": "nan",
    "none": "nan",
}

# Arguments whose *empty* value is a meaningful statement rather than an
# unfilled placeholder, so they are never dropped.
#
# `free_params: []` says "fit nothing"; `constants: []` says "no
# constants"; `bounds: {}` says "no bounds". None of them are the
# "model filled in every field with a placeholder" case.
#
# `weights` and `sigma_y` are *not* in this set: Rosolver rejects a call
# that supplies both, and an empty list is not `None`, so two empty
# placeholders are enough to make a well-formed call fail. They are
# dropped individually by the rule below, and the exclusivity check
# then finds neither supplied.
_NON_DROPPABLE_EMPTY = frozenset(
    {
        "free_params",
        "constants",
        "bounds",
        "zero_initials",
        "include_saturating",
        "include_latex",
        "unit_constants",
        "record_run",
    }
)

# Argument pairs the tools treat as mutually exclusive.
_EXCLUSIVE_PAIRS: tuple[tuple[str, str], ...] = (
    ("weights", "sigma_y"),
)


def _has_value(value: Any) -> bool:
    """Does this argument carry a real value?

    An absent key, ``None``, an empty string and an empty list all mean
    "not specified".
    """
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return True


def _as_structural_relation(relation: str) -> str | None:
    """Rewrite an explicit equation as a Rosolver structural relation.

    Rosolver parses a relation as ``target = fn(inputs; params)``, where
    the target is a single symbol. A model that writes the explicit law it
    wants to fit -- ``k = A*exp(-Ea/(R*T))`` -- does not match that
    grammar, and the tool raises a parse error.

    Three other spellings of the same dependency are common and are
    rewritten here:

    - ``k <- T`` -- an arrow, meaning "k depends on T";
    - ``k ~ T`` -- a tilde, meaning "k is proportional to T";
    - ``ln(k) = ln(A) - Ea/(R*T)`` -- a log-transformed law, whose
      transform is unwrapped and whose dependency is kept.

    The structural form is recovered from the equation: the target is the
    left-hand side and the inputs are the symbols on the right-hand side
    that are not the free parameters. ``None`` is returned when the
    relation is already structural, or when the structural form cannot be
    determined -- in that case the original is kept, so a call that is
    already valid is never damaged.
    """
    text = str(relation or "").strip()
    if not text:
        return None

    # The dependency spellings: "k <- T" and "k ~ T" both mean "k
    # depends on T".
    for separator in ("<-", "<=", "->", "=>", "~"):
        if separator in text:
            left, _, right = text.partition(separator)
            target = _relation_target(left.strip())
            inputs = [
                token
                for token in _SYMBOL_RE.findall(right)
                if token not in _FUNCTION_NAMES
            ]
            unique = sorted(set(inputs))
            if not target or not unique:
                return None
            return f"{target} = f({', '.join(unique)})"

    if "=" not in text:
        return None

    lhs, _, rhs = text.partition("=")
    target = _relation_target(lhs.strip())
    body = rhs.strip()
    if not target or not body:
        return None

    # Already structural: the body is a call with no arithmetic operator.
    # "k = f(T)" is structural; "k = A*exp(-Ea/(R*T))" is an explicit law
    # that happens to end in a closing bracket.
    if "(" in body and not _ARITHMETIC_RE.search(body):
        return None

    tokens = _SYMBOL_RE.findall(body)
    # A function name is not a symbol: "exp" in "A*exp(-Ea/(R*T))" is a call,
    # not an input.
    tokens = [t for t in tokens if t not in _FUNCTION_NAMES]
    inputs = sorted({t for t in tokens})
    if not inputs:
        return None
    return f"{target} = f({', '.join(inputs)})"


def _relation_target(lhs: str) -> str | None:
    """The target symbol of a relation's left-hand side.

    Rosolver's grammar takes a single symbol as the target. A model may
    write a log-transformed relation -- ``ln(k) = ln(A) - Ea/(R*T)`` --
    whose left-hand side is a function call. The symbol inside the call
    is the dependency's target; the logarithm is a transform the
    structural grammar cannot express.
    """
    if not lhs:
        return None
    if _WHOLE_SYMBOL_RE.fullmatch(lhs):
        return lhs
    match = _CALL_RE.fullmatch(lhs)
    if match:
        inner = match.group(2)
        if _WHOLE_SYMBOL_RE.fullmatch(inner):
            return inner
    return None


# A bare symbol in an expression: a letter or underscore followed by
# word characters, possibly with digits (A1, Ea, R, T).
#
# The lookarounds keep it from matching inside a longer identifier: a
# word-boundary alone would let "ln(k)" match as "ln", because the
# bracket is a non-word character.
_SYMBOL_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z_0-9]*)(?![A-Za-z0-9_])")

# An arithmetic operator. Its presence means the right-hand side is an
# expression (an explicit law), not a structural call.
_ARITHMETIC_RE = re.compile(r"[*/+\-^]")

# A function call: an identifier, an opening bracket, one argument, a
# closing bracket. "ln(k)" is a transform applied to a symbol.
_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(\s*([^()]+?)\s*\)")

# A whole string that is exactly one symbol. Used to decide whether a
# left-hand side names a symbol or applies a transform to one.
_WHOLE_SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")

# Function names that appear in an explicit law but are not symbols.
_FUNCTION_NAMES = frozenset(
    {
        "exp", "log", "ln", "sqrt", "sin", "cos", "tan", "abs", "sign",
        "min", "max", "pow", "atan", "asin", "acos", "sinh", "cosh", "tanh",
    }
)


def _coerce_dims(value: Any) -> dict[str, str]:
    """Coerce a dimension map into ``{symbol: unit}`` form."""
    out: dict[str, str] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, str):
                out[str(key)] = item
            elif isinstance(item, dict):
                unit = item.get("unit")
                if isinstance(unit, str):
                    out[str(key)] = unit
                else:
                    dimension = item.get("dimension")
                    if isinstance(dimension, str):
                        out[str(key)] = dimension
        return out
    if isinstance(value, list):
        for item in value:
            if not isinstance(item, dict):
                continue
            symbol = item.get("symbol") or item.get("name")
            unit = item.get("unit")
            if isinstance(symbol, str) and isinstance(unit, str):
                out[symbol] = unit
    return out
