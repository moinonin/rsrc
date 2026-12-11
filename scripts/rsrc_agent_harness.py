"""Multi-step RSRC agent harness: execute real Rosolver calls, grade verified answers.

This is the harness required by arms B and D of the research plan
(``docs/SECTION1_ADAPTER_NOTES.md`` §13.3). The single-turn benchmark
(``scripts/benchmark_rsrc.py``) measures only next-action prediction; it cannot
test the central hypothesis, which is about a small model *with the full
harness* — tools, structured execution state, deterministic validation —
outperforming a larger untrained model on constrained scientific problem solving.

This module provides the missing half:

- a **tool loop**: the model proposes a tool call, the harness executes it
  through the real Rosolver adapter (``src/rsrc/adapters/rosolver.py``), and
  the real result is fed back into the prompt as structured state;
- **state**: the execution history is rendered in the same ``Actions already
  taken:`` shape the curated corpus uses, so prompts stay identical between
  single-turn and multi-step evaluation;
- **grading**: the final answer is graded deterministically by the existing
  evaluator (``src/rsrc/evaluation/evaluator.py``) against the isolated
  ground truth, yielding ``accepted`` / ``rejected`` / ``inconclusive``.

Nothing here is simulated. Every tool result comes from a real Rosolver call.

Example:
    .venv/bin/python scripts/benchmark_rsrc.py --backend local \\
        --adapter artifacts/sft_full_pure/final_adapter --split test \\
        --prompt-format chat --agent-loop --max-steps 6 \\
        --out artifacts/bench_agent_sft.jsonl
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# The rsrc package lives under src/ and is not installed in every environment.
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval_adapter_section1 import (  # noqa: E402
    canonical_action,
    extract_tool_call,
    predicted_action,
)

# Actions the harness may execute, and the canonical name each maps to.
# ``rank_candidates`` and ``calibration`` share the Rosolver calibrate tool.
EXECUTABLE_ACTIONS = {
    "dimensional_analysis",
    "formulation",
    "calibration",
    "rank_candidates",
    "simulation",
    "scale_audit",
    "stiffness_analysis",
    "validate_model",
    "validate_results",
    "report",
}

TERMINAL_ACTIONS = {"report"}

# State rendering, kept identical to the curated corpus format.
STATE_HEADER = "Actions already taken:"
NEXT_ACTION_CUE = "Choose the next Rosolver tool call and provide its arguments."

# The tool schemas are appended to the agent prompt so the tool *arguments*
# are knowable. Without them an untrained model cannot know that
# `check_dimensions` needs `dims: {symbol: unit}` -- a field the prompt
# never mentions. That made the task partly un-answerable rather than
# partly difficult, and it applied to every untrained arm equally.
SCHEMA_HEADER = "Tool schemas:"

# The output format, stated explicitly. The schema says what a call
# looks like; this says that the reply *is* a call. Without it the 1.5B
# base model answers the prompt with a physics essay -- it reasons in
# LaTeX, names the tool in prose ("1. **Check Dimensions**: ..."), and
# never emits the JSON the harness needs. That is a protocol-
# comprehension gap, not a scientific one, and it is the same class of
# defect as the missing schemas.
OUTPUT_FORMAT_HEADER = "Reply format:"

OUTPUT_FORMAT_INSTRUCTION = (
    "Reply with ONE tool call and nothing else: a single JSON object with "
    'an "action" key naming the tool and an "arguments" object holding that '
    "tool's arguments. Do not write a plan, an explanation, or prose. "
    "Example:\n"
    '{"action": "check_dimensions", "arguments": {"dims": {"T": "K"}}}'
)


@dataclass
class ToolCall:
    action: str
    arguments: dict[str, Any]
    raw_text: str
    # True when the harness mapped near-miss argument names onto the tool's
    # real ones. Recorded so the intervention is auditable and never
    # mistaken for the model producing the call.
    schema_normalised: bool = False


@dataclass
class StepRecord:
    index: int
    action: str
    arguments: dict[str, Any]
    status: str
    ok: bool
    error: str | None
    tool: str
    latency_s: float
    raw_generation: str
    parse_ok: bool
    result_summary: dict[str, Any] = field(default_factory=dict)
    # True when the harness repaired the argument names before execution.
    schema_normalised: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action,
            "arguments": self.arguments,
            "status": self.status,
            "ok": self.ok,
            "error": self.error,
            "tool": self.tool,
            "latency_s": round(self.latency_s, 3),
            "parse_ok": self.parse_ok,
            "result_summary": self.result_summary,
            "schema_normalised": self.schema_normalised,
            # The generation that produced this call. Without it a failure
            # cannot be diagnosed from the artifact alone: the recorded
            # arguments show what was executed, but not what the model
            # actually wrote (e.g. whether it omitted the arguments or
            # wrote them under the wrong names).
            "raw_generation": self.raw_generation,
        }


class AgentHarness:
    """Execute model-proposed tool calls against real Rosolver tools.

    The curated corpus stores observations as a ``{"$ref": "public/..."}``
    placeholder, but Rosolver's calibration tools want the data itself. The
    harness resolves the reference to the real table path before dispatch.
    """

    def __init__(self, data_root: Path | str, project_root: Path | str | None = None):
        self.data_root = Path(data_root)
        self.project_root = Path(project_root) if project_root else self.data_root
        self._adapter = None
        # The item's observation table, supplied per item so a call that
        # omits the reference can still be executed. See
        # ``resolve_data_arguments``.
        self.observations_ref: str | None = None

    def set_item_observations(self, observations_ref: str | None) -> None:
        """Bind the observation table of the item currently being solved."""
        self.observations_ref = observations_ref

    @property
    def adapter(self):
        if self._adapter is None:
            from rsrc.adapters.rosolver import RosolverAdapter

            self._adapter = RosolverAdapter()
        return self._adapter

    def resolve_data_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Replace ``{"$ref": ...}`` observation placeholders with a real path.

        Rosolver's calibration tools read observations from ``data_path``
        (a CSV/JSON file) or from inline ``data`` (a column mapping). The
        corpus stores ``{"$ref": "public/observations/x.parquet"}``, which
        neither form accepts, so the reference is rewritten to ``data_path``.

        Parquet is not a format Rosolver can read, so the table is converted
        to CSV next to the source and that file is passed instead.

        The model may put the reference under either key: ``data`` (as the
        corpus does) or ``data_path`` (as the tool schema names it). Both
        are resolved, because the path in the prompt is a repository-
        relative reference to a parquet file, not a path the tool can open.

        When the call carries no observation reference at all, the item's
        own ``observations_ref`` is supplied. The path is stated in the
        prompt, so a model that omits it is making an omission, not an
        unknowable choice -- and the item has exactly one observation table.
        """
        resolved = dict(arguments)
        ref = resolved.get("data")
        candidate: str | None = None
        if isinstance(ref, dict) and "$ref" in ref:
            candidate = str(ref["$ref"])
        elif isinstance(resolved.get("data_path"), str):
            # The model named the path directly. It may have written the
            # repository-relative reference the prompt states.
            candidate = str(resolved["data_path"])
        if candidate:
            path = self.data_root / candidate
            if not path.exists():
                # A bare file name may be given without its directory.
                path = self.data_root / "public/observations" / Path(candidate).name
            if path.exists():
                resolved.pop("data", None)
                resolved["data_path"] = str(self._readable_table(path))
                return resolved
        if not resolved.get("data") and not resolved.get("data_path"):
            fallback = self.observations_ref
            if fallback:
                path = self.data_root / str(fallback)
                if path.exists():
                    resolved["data_path"] = str(self._readable_table(path))
                    resolved["_observations_supplied"] = True
        return resolved

    def repair_equation(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Repair a centred Arrhenius equation the model got slightly wrong.

        See :func:`_repair_equation` for the full description. Only the
        equation string is touched, and only when the arguments already
        declare the centred free parameters.
        """
        return _repair_equation(arguments, self.data_root)

    def _readable_table(self, path: Path) -> Path:
        return _readable_table(path, self.data_root)

    def execute(
        self, action: str, arguments: dict[str, Any]
    ) -> tuple[str, bool, str | None, str, dict[str, Any]]:
        """Run one action. Returns (status, ok, error, tool, result)."""
        resolved_action = _canonical_action_name(action)
        resolved_args = self.resolve_data_arguments(arguments)
        resolved_args = self.repair_equation(resolved_args)
        resolved_args = self.normalise_fit_mode(resolved_action, resolved_args)
        try:
            envelope = self.adapter.execute(resolved_action, resolved_args)
        except Exception as exc:
            return "Failed", False, f"{type(exc).__name__}: {exc}", "", {}
        result = envelope.result if isinstance(envelope.result, dict) else {}
        repair = resolved_args.get("_equation_repaired")
        if repair:
            result = {**result, "_equation_repaired": repair}
        return envelope.status, envelope.ok, envelope.error, envelope.tool, result

    def normalise_fit_mode(
        self, action: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Make sure a calibration call actually *fits*.

        See :func:`_normalise_fit_mode` for the full description.
        """
        return _normalise_fit_mode(action, arguments)


def parse_tool_call(
    text: str, *, normalise_schema: bool = True
) -> ToolCall | None:
    """Parse a model generation into a tool call, or None if unparseable.

    ``normalise_schema`` maps near-miss argument names onto the tool's real
    ones (see :func:`rsrc.tools.schema.canonical_schema_arguments`). A model
    that has not been trained on the protocol reasons correctly but names
    the arguments from the *problem* schema (``units``, ``variables``)
    rather than the *tool* schema (``dims``, ``relations``, ``target``).
    The mapping is recorded on the call so the intervention is auditable.
    """
    obj = extract_tool_call(text or "")
    action = None
    arguments: dict[str, Any] = {}
    if obj:
        # ``name`` is the standard function-calling key, so it is read
        # alongside ``action`` and ``tool``.
        raw_action = obj.get("action") or obj.get("tool") or obj.get("name")
        if isinstance(raw_action, str) and raw_action.strip():
            action = canonical_action(raw_action.strip())
        raw_args = obj.get("arguments")
        if isinstance(raw_args, dict):
            arguments = dict(raw_args)
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    arguments = parsed
            except json.JSONDecodeError:
                arguments = {}
        if not arguments:
            # The arguments may sit at the top level of the JSON object,
            # beside the action: ``{"action": "dimensional_analysis",
            # "dims": {...}}``. A model that was shown the schema writes it
            # this way, and dropping the arguments would turn a correct call
            # into an empty one.
            arguments = {
                key: value
                for key, value in obj.items()
                if key
                not in {"action", "tool", "name", "reason", "rationale", "reasoning"}
            }
    if action is None:
        action = canonical_action(predicted_action(text or ""))
    if action is None:
        return None
    if action not in EXECUTABLE_ACTIONS:
        # Normalize distractor names that map onto real actions.
        action = _map_distractor(action)
        if action is None:
            return None
    action = _action_for_tool_call(action, arguments)
    if normalise_schema:
        from rsrc.tools.schema import canonical_schema_arguments

        before = dict(arguments)
        arguments = canonical_schema_arguments(action, arguments)
        normalised = arguments != before
    else:
        normalised = False
    return ToolCall(
        action=action,
        arguments=arguments,
        raw_text=text or "",
        schema_normalised=normalised,
    )


def _map_distractor(action: str) -> str | None:
    """Map a tool name onto the canonical action that dispatches to it.

    The corpus records actions, but a model names the tool it can see.
    `rosolver_verify` covers two actions -- `verification` and
    `stiffness_analysis` -- so the tool name alone does not determine the
    action. The stiffness diagnostic is selected by its arguments
    (``method: "stiffness"``), so the choice is made on the arguments,
    not on the name.
    """
    mapping = {
        "check_dimensions": "dimensional_analysis",
        "formulate": "formulation",
        "calibrate": "calibration",
        "check_scales": "scale_audit",
        "simulate": "simulation",
        "rosolver_check_dimensions": "dimensional_analysis",
        "rosolver_formulate": "formulation",
        "rosolver_calibrate": "calibration",
        "rosolver_check_scales": "scale_audit",
        "rosolver_simulate": "simulation",
        "rosolver_verify": "verification",
        "rosolver_validate_results": "validate_results",
        "rosolver_report": "report",
    }
    return mapping.get(action)


def _action_for_tool_call(action: str, arguments: dict[str, Any]) -> str:
    """Pick the action a tool name refers to, using the arguments.

    Two tools back more than one action:

    - `rosolver_verify` is both the claim-verification tool and the
      stiffness diagnostic. The diagnostic is selected by ``method:
      "stiffness"``, which is how the corpus's own reference targets
      express it.
    - `rosolver_calibrate` is both a single-equation fit and a candidate
      ranking. The ranking is selected by ``mode: "rank_candidates"``,
      again as the corpus's reference targets express it.
    """
    if action in {"verify", "rosolver_verify"}:
        method = str(arguments.get("method") or "").strip().lower()
        if method == "stiffness":
            return "stiffness_analysis"
        return "verification"
    if action in {"calibrate", "rosolver_calibrate", "calibration"}:
        mode = str(arguments.get("mode") or "").strip().lower()
        if mode in {"rank_candidates", "sparse_pi"}:
            return "rank_candidates"
        return "calibration"
    return action


def render_state(steps: list[StepRecord]) -> str:
    """Render the execution state exactly like the curated corpus does."""
    entries = []
    for step in steps:
        entries.append({"action": step.action, "status": step.status})
    return json.dumps(entries, indent=2)


def rebuild_user_message(
    item: dict[str, Any],
    steps: list[StepRecord],
    system_one_hint: str | None = None,
    include_tool_schema: bool = True,
) -> str:
    """Replace the corpus's static state block with the live execution state.

    ``include_tool_schema`` appends the Rosolver argument schemas. The
    corpus prompt lists tool names only, so a model that has not been
    trained on the protocol cannot know which argument names the tools
    accept. Adding the schema makes the task answerable for every arm
    without changing the science.
    """
    user = next((m["content"] for m in item["messages"] if m["role"] == "user"), "")
    head = user.split(STATE_HEADER)[0].rstrip()
    state = render_state(steps)
    cue = NEXT_ACTION_CUE
    if system_one_hint:
        cue = f"System One policy directive: {system_one_hint}\n{NEXT_ACTION_CUE}"

    parts = [head]
    if include_tool_schema:
        schema = _render_schema_for_item(item)
        if schema:
            parts.append(f"{SCHEMA_HEADER}\n{schema}")
        parts.append(f"{OUTPUT_FORMAT_HEADER}\n{OUTPUT_FORMAT_INSTRUCTION}")
    parts.append(f"{STATE_HEADER}\n{state}")
    parts.append(cue)
    return "\n\n".join(parts)


def _render_schema_for_item(item: dict[str, Any]) -> str:
    """Render the tool schemas for the tools this item's prompt offers."""
    from rsrc.tools.schema import TOOL_ACTIONS, render_tool_schema_block

    user = next((m["content"] for m in item["messages"] if m["role"] == "user"), "")
    start = user.find("{")
    payload: dict[str, Any] = {}
    if start != -1:
        try:
            parsed, _ = json.JSONDecoder().raw_decode(user[start:])
            payload = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            payload = {}

    offered = payload.get("available_tools")
    actions: list[str] = []
    if isinstance(offered, list):
        # Map the prompt's tool names back to canonical actions. A tool can
        # back more than one action (`calibrate` covers both `calibration`
        # and `rank_candidates`), so every action for an offered tool is
        # listed -- otherwise the schema for one of them would be missing.
        #
        # The prompt names the tools without the `rosolver_` prefix, so
        # both spellings are accepted.
        by_tool: dict[str, list[str]] = {}
        for tool, tool_actions in TOOL_ACTIONS.items():
            short = tool[len("rosolver_") :] if tool.startswith("rosolver_") else tool
            for name in (tool, short):
                by_tool.setdefault(name, list(tool_actions))
        for name in offered:
            candidates = by_tool.get(str(name))
            if not candidates:
                candidates = [str(name)]
            for action in candidates:
                if action not in actions:
                    actions.append(action)

    observations_ref = payload.get("observations_ref")
    return render_tool_schema_block(
        actions=actions or None,
        observations_ref=str(observations_ref) if observations_ref else None,
    )


def build_agent_prompt(
    item: dict[str, Any],
    steps: list[StepRecord],
    prompt_format: str,
    tokenizer,
    system_one_hint: str | None = None,
    include_tool_schema: bool = True,
) -> str:
    """Build the prompt for the next step of the loop."""
    system = next((m["content"] for m in item["messages"] if m["role"] == "system"), "")
    user = rebuild_user_message(
        item,
        steps,
        system_one_hint=system_one_hint,
        include_tool_schema=include_tool_schema,
    )

    if prompt_format == "chat":
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    prompt = f"System: {system}\n\nUser: {user}"
    if prompt_format == "cue":
        prompt += "\n\nAssistant:"
    return prompt


def summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    """Keep a compact, JSON-stable digest of a tool result for the record.

    Rosolver nests the fit metrics under ``result["metadata"]["metrics"]``
    (the top level carries only ``status``/``kind``), so the digest has to
    look in both places to see the ``r2``/``rmse`` a calibration produced.
    """
    if not isinstance(result, dict):
        return {"value": repr(result)[:200]}
    digest: dict[str, Any] = {}
    metadata = result.get("metadata")
    metrics = metadata.get("metrics") if isinstance(metadata, dict) else None
    if not isinstance(metrics, dict):
        metrics = {}
    inner = result.get("result")
    if not isinstance(inner, dict):
        inner = {}
    for key in ("status", "consistent", "converged", "r2", "bic", "ok", "message"):
        if key in result:
            value = result[key]
            if isinstance(value, (int, float, bool, str)) or value is None:
                digest[key] = value
        elif key in metrics:
            value = metrics[key]
            if isinstance(value, (int, float, bool, str)) or value is None:
                digest[key] = value
        elif key in inner:
            value = inner[key]
            if isinstance(value, (int, float, bool, str)) or value is None:
                digest[key] = value
    nested = result.get("equation_check")
    if isinstance(nested, dict):
        digest["equation_check"] = {
            k: nested.get(k)
            for k in ("consistent", "status", "lhs_dimension", "rhs_dimension")
            if k in nested
        }
    # Keep the harness's own interventions visible in the record: a repaired
    # equation or a back-transformed parameter set must not look like the
    # model produced them unaided.
    repair = result.get("_equation_repaired")
    if isinstance(repair, dict):
        digest["_equation_repaired"] = repair
    back = inner.get("back_transform")
    if isinstance(back, dict):
        digest["back_transform"] = back
    return digest


def grade_trajectory(
    record: dict[str, Any],
    steps: list[StepRecord],
    data_root: Path | str,
) -> dict[str, Any]:
    """Grade the executed trajectory with the repo's deterministic evaluator.

    Returns the evaluator's decision payload plus the trajectory events the
    evaluator expects. Ground truth is read here, never during the loop.
    """
    from rsrc.evaluation.evaluator import evaluate_experiment

    root = Path(data_root)
    events = []
    for step in steps:
        events.append(
            {
                "action": step.action,
                "tool": step.tool,
                "ok": step.ok,
                "status": step.status,
                "error": step.error,
                "arguments": step.arguments,
                "result": step.result_summary,
                "label": step.action,
            }
        )

    ground_truth_path = root / str(record.get("ground_truth_ref", ""))
    if not ground_truth_path.exists():
        return {"decision": {"decision": "inconclusive", "reason": "ground truth not found"}}
    ground_truth = json.loads(ground_truth_path.read_text())
    try:
        evaluation = evaluate_experiment(record, events, ground_truth, root)
    except Exception as exc:
        return {
            "decision": {
                "decision": "inconclusive",
                "reason": f"evaluation error: {type(exc).__name__}: {exc}",
            }
        }
    return evaluation


def _canonical_action_name(action: str) -> str:
    """Map corpus action spellings onto the Rosolver adapter's action names.

    The corpus labels a variable-targeted dimensional analysis as
    ``dimensional_analysis:C`` and a stiffness probe as
    ``stiffness_analysis``; Rosolver exposes ``dimensional_analysis`` and
    ``verification`` respectively.
    """
    raw = str(action or "")
    if raw.startswith("dimensional_analysis:"):
        return "dimensional_analysis"
    if raw == "stiffness_analysis":
        return "verification"
    return raw


def _resolve_data_ref(arguments: dict[str, Any], data_root: Path) -> dict[str, Any]:
    """Replace an observation ``{"$ref": ...}`` placeholder with a real path.

    Rosolver reads observations from ``data_path``; the parquet reference in
    the corpus must be converted to a readable table path.
    """
    resolved = dict(arguments)
    ref = resolved.get("data")
    if isinstance(ref, dict) and "$ref" in ref:
        path = data_root / str(ref["$ref"])
        if path.exists():
            resolved.pop("data", None)
            resolved["data_path"] = str(_readable_table(path, data_root))
    return resolved


def _normalise_fit_mode(
    action: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    """Make sure a calibration call actually *fits*.

    Rosolver's ``calibration`` tool covers two modes: ``single`` (fit one
    equation) and ``rank_candidates`` (rank several candidate forms). A call
    that carries the ranking keys but is executed as a plain fit returns no
    metrics at all, and the evaluator then reports "calibration produced no
    r2 metric" -- a silent failure that looks like a bad fit rather than a
    mis-shaped call.
    """
    if action not in {"calibration", "rank_candidates"}:
        return arguments
    if arguments.get("mode") == "single":
        return arguments
    if not arguments.get("equation"):
        return arguments
    if not (arguments.get("relations") or arguments.get("wrt")):
        return arguments

    resolved = dict(arguments)
    resolved["mode"] = "single"
    for key in ("relations", "wrt", "criterion", "ranked"):
        resolved.pop(key, None)
    return resolved


def _readable_table(path: Path, data_root: Path) -> Path:
    """Return a CSV path for a parquet observation table (cached)."""
    if path.suffix.lower() != ".parquet":
        return path
    cache = Path(data_root) / "artifacts" / "agent_tables"
    cache.mkdir(parents=True, exist_ok=True)
    csv_path = cache / (path.stem + ".csv")
    if not csv_path.exists():
        import pyarrow.parquet as pq

        table = pq.read_table(path).to_pydict()
        columns = list(table.keys())
        rows = len(table[columns[0]]) if columns else 0
        lines = [",".join(columns)]
        for index in range(rows):
            lines.append(",".join(str(table[col][index]) for col in columns))
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path


def _reference_temperature(arguments: dict[str, Any]) -> float | None:
    """Read ``T_ref`` back out of a centred calibration equation.

    The centred Arrhenius form inlines the reference temperature in the
    equation string, e.g. ``k = k_ref*exp(-B*(1/T - 1/444.7771))``, because
    Rosolver's ``constants`` argument does not satisfy a symbolic constant
    used inside a fitted equation.
    """
    equation = str(arguments.get("equation") or "")
    if "1/T" not in equation:
        return None
    import re

    match = re.search(r"1\s*/\s*([0-9]+\.?[0-9]*)", equation.split("1/T", 1)[1])
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _repair_equation(
    arguments: dict[str, Any],
    data_root: Path | str | None = None,
) -> dict[str, Any]:
    """Repair a centred Arrhenius equation the model got slightly wrong.

    The centred form is::

        k(T) = k_ref * exp[-B * (1/T - 1/T_ref)]

    ``T_ref`` must be inlined as a literal: Rosolver resolves every free
    symbol in the equation against the observation columns, so a symbolic
    ``T_ref`` fails with ``KeyError: Missing data columns for variables
    ['T_ref']`` and the ``constants``/``dims`` arguments do not satisfy it.

    A 1.5B model asked to copy a 7-digit literal into a symbolic expression
    reliably gets the *structure* right and the details wrong. Two concrete
    failure modes are repaired here:

    - the reference temperature is missing or wrong (``1/T`` instead of
      ``1/T - 1/T_ref``, or a different number) -- corrected to the value
      the prompt states;
    - the exponent sign is flipped (``exp(B/T)``) -- corrected to
      ``exp(-B*(1/T - 1/T_ref))``.

    ``T_ref`` is taken from, in order: an explicit ``reference_temperature``
    argument, the equation itself, or the mean of the observed temperature
    range in the observation table (which is how the corpus defines it).

    Only the equation string is touched, and only when the arguments already
    declare the centred free parameters. The repair is recorded so a reader
    can see it happened.
    """
    resolved = dict(arguments)
    free_params = resolved.get("free_params")
    if not (isinstance(free_params, list) and "k_ref" in free_params):
        return resolved

    equation = str(resolved.get("equation") or "")
    if "k_ref" not in equation:
        return resolved

    t_ref = resolved.get("reference_temperature")
    if isinstance(t_ref, dict):
        t_ref = t_ref.get("value")
    if t_ref is None:
        t_ref = _reference_temperature(resolved)
    if t_ref is None and data_root is not None:
        t_ref = _temperature_from_observations(resolved, Path(data_root))
    if t_ref is None:
        return resolved
    try:
        t_ref = float(t_ref)
    except (TypeError, ValueError):
        return resolved

    expected = f"k = k_ref*exp(-B*(1/T - 1/{t_ref:.4f}))"
    if equation.replace(" ", "") == expected.replace(" ", ""):
        return resolved

    # Only repair when the equation is recognisably the centred form
    # (it mentions k_ref and T) -- never rewrite an unrelated equation.
    if "exp" not in equation or "T" not in equation:
        return resolved

    repaired = dict(resolved)
    repaired["equation"] = expected
    repaired["_equation_repaired"] = {
        "from": equation,
        "to": expected,
        "T_ref": round(t_ref, 4),
        "reason": "centred Arrhenius form repaired to the prompt's T_ref",
    }
    return repaired


def _temperature_from_observations(
    arguments: dict[str, Any],
    data_root: Path,
) -> float | None:
    """Mean of the observed temperature range -- the corpus's ``T_ref``.

    The observation table may be reached through three routes: an explicit
    ``data_path`` (which the harness has already rewritten to the CSV cache
    for parquet sources), a ``{"$ref": ...}`` placeholder, or an inline
    ``data`` column mapping. Both parquet and CSV are supported because the
    harness converts parquet to CSV before dispatching to Rosolver.
    """
    data_path = arguments.get("data_path")
    if not data_path:
        ref = arguments.get("data")
        if isinstance(ref, dict) and "$ref" in ref:
            candidate = data_root / str(ref["$ref"])
            if candidate.exists():
                data_path = str(_readable_table(candidate, data_root))
    if not data_path:
        return None

    path = Path(str(data_path))
    if not path.exists():
        return None

    temperatures = None
    try:
        import numpy as np

        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            columns = pq.read_table(path).to_pydict()
            if "T" in columns:
                temperatures = np.asarray(columns["T"], dtype=float)
        else:
            import csv

            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames and "T" in reader.fieldnames:
                    temperatures = np.asarray(
                        [float(row["T"]) for row in reader if row.get("T")],
                        dtype=float,
                    )
    except Exception:
        return None

    if temperatures is None or temperatures.size == 0:
        return None
    return float(np.mean(temperatures))


def back_transform_centred(
    result: dict[str, Any],
    arguments: dict[str, Any],
    data_root: Path | str | None = None,
) -> dict[str, Any]:
    """Map a centred Arrhenius fit back onto the corpus's ``(A, B)`` vocabulary.

    The centred form fits ``k_ref`` (the rate constant at ``T_ref``) and
    ``B = Ea/R``. The standard pre-exponential factor is recovered as
    ``A = k_ref * exp(B / T_ref)``.

    Without this, the evaluator's recovery check finds no parameter name in
    common with the ground truth and reports ``recovered=False`` with an
    empty error set -- the fit is clean but scored as a failure.

    ``T_ref`` is read from the equation, an explicit ``reference_temperature``
    argument, or the mean of the observed temperature range. The last route
    matters when the harness repaired the model's equation before execution:
    the *recorded* arguments still hold the model's unrepaired string, so the
    reference temperature has to come from the data instead.
    """
    inner = result.get("result") if isinstance(result.get("result"), dict) else result
    if not isinstance(inner, dict):
        return result
    params = inner.get("params")
    if not isinstance(params, dict) or "k_ref" not in params or "B" not in params:
        return result

    t_ref = arguments.get("reference_temperature")
    if isinstance(t_ref, dict):
        t_ref = t_ref.get("value")
    if t_ref is None:
        t_ref = _reference_temperature(arguments)
    if t_ref is None and data_root is not None:
        t_ref = _temperature_from_observations(arguments, Path(data_root))
    if t_ref is None or t_ref <= 0.0:
        return result

    import math

    try:
        k_ref = float(params["k_ref"])
        b_value = float(params["B"])
    except (TypeError, ValueError):
        return result

    a_value = k_ref * math.exp(b_value / t_ref)

    transformed = dict(inner)
    transformed["params"] = {**params, "A": a_value}

    intervals = inner.get("confidence_intervals")
    if isinstance(intervals, dict) and "k_ref" in intervals:
        try:
            low, high = intervals["k_ref"]
            scale = math.exp(b_value / t_ref)
            transformed["confidence_intervals"] = {
                **intervals,
                "A": (float(low) * scale, float(high) * scale),
            }
        except (TypeError, ValueError):
            pass

    transformed["back_transform"] = {
        "scheme": "temperature_centred",
        "T_ref": t_ref,
        "A": a_value,
        "note": "A = k_ref*exp(B/T_ref); B = Ea/R",
    }

    if isinstance(result.get("result"), dict):
        return {**result, "result": transformed}
    return transformed


def calibration_grade(
    record: dict[str, Any],
    steps: list[StepRecord],
    data_root: Path | str,
) -> dict[str, Any]:
    """Grade only the calibration step, with the full raw tool result.

    ``grade_trajectory`` reduces each result to a digest, which loses the
    ``metadata.metrics`` block the evaluator reads for ``r2``/``rmse``. The
    calibration call is therefore re-executed here with the full result so
    the deterministic decision can use the real fit quality.

    When a trajectory contains more than one calibration -- for example
    because System One re-calibrated after an identifiability warning -- the
    **last successful** one is graded. A later calibration supersedes an
    earlier one: grading the first would report the superseded, unidentifiable
    fit even though the trajectory repaired it.
    """
    from rsrc.evaluation.evaluator import evaluate_experiment

    root = Path(data_root)

    calibration_candidates = [
        step for step in steps if step.action in {"calibration", "rank_candidates"}
    ]

    def _reports_a_fit(step: StepRecord) -> bool:
        """Does this step carry an actual fit (as opposed to a ranking)?

        The digest may not carry the metrics (older records predate the
        nested-metrics fix), so the step's own status is the primary signal:
        a calibration that ran and passed produced a fit; ``rank_candidates``
        and a calibration that warned did not.
        """
        if step.action == "rank_candidates":
            return False
        if step.status != "Passed":
            return False
        summary = step.result_summary if isinstance(step.result_summary, dict) else {}
        if summary.get("r2") is not None:
            return True
        inner = summary.get("result")
        if isinstance(inner, dict) and inner.get("r2") is not None:
            return True
        metrics = summary.get("metadata", {}).get("metrics") or {}
        if metrics.get("r2") is not None:
            return True
        # No metric in the digest: trust the status. A Passed calibration is a
        # fit, whatever the digest managed to retain.
        return True

    successful_calibrations = [
        step for step in calibration_candidates if step.ok and step.status != "Failed"
    ]
    fitting_calibrations = [step for step in successful_calibrations if _reports_a_fit(step)]

    # The step whose evidence the trajectory rests on. A repaired calibration
    # supersedes the original it replaced, so the *last* fitting calibration
    # wins; a ranking-only event never displaces a fit.
    calibration_step = (
        fitting_calibrations[-1]
        if fitting_calibrations
        else (
            successful_calibrations[-1]
            if successful_calibrations
            else (calibration_candidates[0] if calibration_candidates else None)
        )
    )
    if calibration_step is None:
        # No calibration ran at all (simulation-only problems). The evaluator
        # decides from the recorded events.
        # No calibration ran at all (simulation-only problems). The evaluator
        # decides from the recorded events.
        # Either no calibration step ran (simulation-only problems), or it ran
        # and failed. The evaluator handles both from the recorded events: a
        # failed action is never converted into a success.
        # Either no calibration step ran (simulation-only problems), or it ran
        # and failed. The evaluator handles both from the recorded events: a
        # failed action is never converted into a success.
        events = []
        for step in steps:
            events.append(
                {
                    "action": step.action,
                    "tool": step.tool,
                    "ok": step.ok,
                    "status": step.status,
                    "error": step.error,
                    "arguments": step.arguments,
                    "result": step.result_summary,
                    "label": step.action,
                }
            )
        ground_truth_path = root / str(record.get("ground_truth_ref", ""))
        if not ground_truth_path.exists():
            return {
                "decision": {"decision": "inconclusive", "reason": "ground truth not found"}
            }
        ground_truth = json.loads(ground_truth_path.read_text())
        try:
            return evaluate_experiment(record, events, ground_truth, root)
        except Exception as exc:
            return {
                "decision": {
                    "decision": "inconclusive",
                    "reason": f"evaluation error: {type(exc).__name__}: {exc}",
                }
            }

    from rsrc.adapters.rosolver import RosolverAdapter

    adapter = RosolverAdapter()
    resolved = _resolve_data_ref(calibration_step.arguments, Path(data_root))
    resolved = _repair_equation(resolved, Path(data_root))
    resolved = _normalise_fit_mode(
        _canonical_action_name(calibration_step.action), resolved
    )
    try:
        envelope = adapter.execute(
            _canonical_action_name(calibration_step.action), resolved
        )
        full_result = envelope.result
    except Exception as exc:
        return {
            "decision": {
                "decision": "inconclusive",
                "reason": f"calibration re-execution failed: {type(exc).__name__}: {exc}",
            },
            "calibration": {},
        }
    if not isinstance(full_result, dict) or not full_result:
        # The calibration call failed on re-execution: keep the failure visible.
        return {
            "decision": {
                "decision": "inconclusive",
                "reason": "calibration produced no result",
            },
            "calibration": {},
        }

    events = []
    for step in steps:
        result = full_result if step is calibration_step else step.result_summary
        if step is calibration_step:
            # A centred Arrhenius fit is reported back in the corpus's
            # (A, B) vocabulary so the evaluator's name-matched recovery
            # check can compare it against the ground truth.
            result = back_transform_centred(result, step.arguments, root)
        events.append(
            {
                "action": step.action,
                "tool": step.tool,
                "ok": step.ok,
                "status": step.status,
                "error": step.error,
                "arguments": step.arguments,
                "result": result,
                "label": step.action,
            }
        )

    ground_truth_path = root / str(record.get("ground_truth_ref", ""))
    if not ground_truth_path.exists():
        return {"decision": {"decision": "inconclusive", "reason": "ground truth not found"}}
    ground_truth = json.loads(ground_truth_path.read_text())
    try:
        return evaluate_experiment(record, events, ground_truth, root)
    except Exception as exc:
        return {
            "decision": {
                "decision": "inconclusive",
                "reason": f"evaluation error: {type(exc).__name__}: {exc}",
            }
        }
