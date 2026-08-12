"""
Generates a structured Figma edit plan from selected CRO recommendations and
the frame's actual node tree (IDs, positions, current text/fill), via the
same two backends as cro_agent.py (CRO_VISION_BACKEND). The caller (code.ts)
applies the resulting operations to a DUPLICATE of the frame, never the
original.

Three tiers of operations:
- Edits to EXISTING nodes — update_text, set_fill_color, resize,
  set_font_size, set_padding — mechanically safe, no layout judgment
  involved.
- Creating NEW content — duplicate_node, add_text_node — riskier, since it
  requires positioning judgment. duplicate_node is deliberately preferred
  over inventing a node from scratch: cloning an existing element (a
  button, a card) inherits its real styling/fonts/effects, so the result
  looks native to the design rather than guessed. add_text_node is for
  standalone microcopy with no similar existing element to clone.
- create_copy_variants — for headline/CTA/microcopy WORDING recommendations,
  produces exactly 3 psychological-framework-labeled variants; the caller
  turns these into a real, toggleable Figma Component Variant set rather
  than picking a single winner on Claude's behalf.

New nodes don't exist yet when the plan is generated, so Claude references
them via a `new_node_ref` string it invents on the duplicate_node/
add_text_node operation that creates them, and later operations may target
either that ref directly (the new node itself) or "ref::original_id" (a
descendant of a duplicated subtree, identified by the ORIGINAL node's id
that the corresponding descendant in the clone corresponds to). Operations
are applied in list order, so a ref must be declared before it's used —
_validate_and_filter_operations() enforces this defensively.

fix_contrast is a fourth, special case: Claude only identifies the (text,
background) node pair, never a color. The actual replacement hex is computed
deterministically server-side (see _fix_text_contrast) against a real WCAG
2.1 contrast ratio target, then rewritten into an ordinary set_fill_color
operation before the plan ever reaches the client — the plugin never has to
know fix_contrast existed.

Recommendations that even these operations can't express are returned
in `unsupported` for manual review, rather than being force-fit.

This is a text-only task (the node tree and recommendations are plain JSON,
no image), so unlike cro_agent.py's Claude Code path, no temp file or Read
tool permission is needed here.
"""

import asyncio
import colorsys
import json
import logging
import os
import re
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

from anthropic import APIConnectionError, APIStatusError, AsyncAnthropic

logger = logging.getLogger("conversionagent.edit_agent")

CRO_VISION_BACKEND = os.environ.get("CRO_VISION_BACKEND", "api").strip().lower()

EDIT_MODEL = "claude-sonnet-5"
MAX_OUTPUT_TOKENS = 4096

CLAUDE_CODE_BINARY = "claude"
CLAUDE_CODE_MODEL = os.environ.get("CLAUDE_CODE_MODEL", "sonnet")
CLAUDE_CODE_TIMEOUT_SECONDS = float(os.environ.get("CLAUDE_CODE_TIMEOUT_SECONDS", "240"))

# Operations Claude may emit. fix_contrast is model-facing only — it is
# always resolved into a set_fill_color operation (or dropped) before a plan
# reaches the client, so it never appears in a response's `operations` list.
MODEL_OPERATIONS = (
    "update_text",
    "set_fill_color",
    "resize",
    "set_font_size",
    "set_padding",
    "duplicate_node",
    "add_text_node",
    "create_copy_variants",
    "fix_contrast",
)
# Operations the plugin (code.ts) knows how to apply — what a validated plan
# is actually allowed to contain in its response.
CLIENT_OPERATIONS = (
    "update_text",
    "set_fill_color",
    "resize",
    "set_font_size",
    "set_padding",
    "duplicate_node",
    "add_text_node",
    "create_copy_variants",
)
POSITION_KEYWORDS = ("below", "above", "left_of", "right_of")
CREATION_OPERATIONS = ("duplicate_node", "add_text_node")
COPY_FRAMEWORKS = ("benefit_driven", "loss_aversion", "social_proof")

# WCAG 2.1 AA: 4.5:1 for normal text, 3:1 for "large" text (>=24px, or >=19px
# bold — bold isn't captured in the node payload, so 24px is used as the
# single threshold here).
CONTRAST_TARGET_NORMAL = 4.5
CONTRAST_TARGET_LARGE = 3.0
LARGE_TEXT_FONT_SIZE = 24.0

SYSTEM_PROMPT = """You are a precise Figma design-editing assistant. You will be given:
1. A flattened list of nodes from a Figma frame (id, name, type, x, y, width, height, and — where \
applicable — current text characters, font size, and fill color as a hex string).
2. A list of CRO (conversion rate optimization) recommendations the user has chosen to apply.

Your job is to translate each recommendation into zero or more precise edit operations. You must \
reference only node_id values that appear in the provided node list (or a ref you yourself declared \
earlier in this same plan — see below). Never invent a node_id that isn't real or declared.

Operations that edit an EXISTING node:
- update_text: change a TEXT node's characters. Use this ONLY for mechanical text fixes that aren't \
about persuasive wording — typo fixes, capitalization, factual corrections. For any recommendation \
about headline/CTA/microcopy WORDING (i.e. persuasive rewrites), use create_copy_variants instead, \
never update_text.
- set_fill_color: change a node's solid fill color, given as a hex string like "#0066CC" (use for \
general color/branding fixes that are NOT about text-vs-background contrast — for a contrast problem, \
use fix_contrast instead, which computes the exact safe color for you).
- resize: change a node's width and height in pixels (use for touch-target or emphasis sizing fixes to \
a node's OUTER dimensions).
- set_font_size: change a TEXT node's font size in pixels (use for legibility/emphasis fixes)
- set_padding: change an auto-layout container's internal padding, given as padding_top/padding_right/ \
padding_bottom/padding_left in pixels (only set the sides that need to change; leave the others null). \
Use this — not resize — whenever the fix is about internal breathing room/spacing inside a container, \
rather than the container's outer size.
- fix_contrast: use whenever a recommendation is about insufficient contrast between a text node and \
its background. Give `node_id` (the TEXT node) and `background_node_id` (the node from the list whose \
fill is the perceived background behind that text — infer this from which node's bounding box contains \
or sits directly behind the text node's position). Do NOT set a color yourself for this operation — the \
exact safe replacement color is computed deterministically from the real current colors, not guessed.

Operations that create a NEW node:
- duplicate_node: clone an existing node (a button, a card, a list item) so the new element inherits \
real styling instead of being invented from scratch. `node_id` is the id of the node to clone. \
`position` (one of "below", "above", "left_of", "right_of") and `gap` (pixels) place it relative to \
the node being cloned. `new_node_ref` is a short id YOU invent (e.g. "secondary_cta") to refer to the \
clone in later operations. You may optionally set `new_text` and/or `color` to immediately relabel or \
recolor the clone, but ONLY if the cloned node itself is a TEXT node — if the text you want to change \
is a child of the cloned node (e.g. a label inside a button), use a separate update_text operation \
afterward targeting "new_node_ref::original_child_id", where original_child_id is that child's real id \
from the node list (the id of the child in the ORIGINAL node you cloned, not the clone).
- add_text_node: create a brand-new standalone TEXT node — use this only when there's no existing \
similar element to duplicate (e.g. a short reassurance line with no matching element nearby). `node_id` \
is the id of an existing node to anchor to; `position`/`gap` place the new text relative to it; \
`new_text`, `font_size`, and `color` set its content and style; `new_node_ref` is a short id you invent \
for it (only useful if a later operation needs to reference it, which is uncommon for a leaf text node).
- create_copy_variants: for ANY recommendation about headline/CTA/microcopy WORDING, produce exactly 3 \
meaningfully different variants — never near-synonyms — one per psychological framework: \
"benefit_driven" (leads with the concrete upside), "loss_aversion" (leads with what's lost by not \
acting), "social_proof" (leads with what others are already doing). `node_id` is the element being \
varied — this may be the TEXT node itself, or a container (e.g. a button frame) whose nested text is \
what actually changes. If `node_id` is not itself a TEXT node, also set `text_node_id` to the real id \
of the specific TEXT descendant within it whose characters should change for every variant. `variants` \
is an array of exactly 3 objects, each with `framework` (one of the three values above) and `text` (the \
full replacement copy for that variant).

Prefer duplicate_node over add_text_node whenever a visually similar element already exists to clone — \
it produces a far more native-looking result than inventing colors and fonts from scratch.

Operations are applied in the order you list them, so any operation referencing a new_node_ref (or \
"new_node_ref::child_id") must come AFTER the duplicate_node/add_text_node operation that declares it.

If a recommendation needs something none of these operations can express — new images/logos, \
multi-element layout restructuring, anything requiring visual judgment beyond simple duplication or \
text insertion — do NOT force it into an operation. Add it to `unsupported` with a short, specific \
reason instead. It is much better to skip a recommendation than to apply a wrong, ugly, or overlapping \
edit. A single recommendation may produce multiple operations or none at all.

Respond only with the structured JSON your output schema requires."""

EDIT_PLAN_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": list(MODEL_OPERATIONS)},
                    "node_id": {"type": "string"},
                    "new_text": {"type": ["string", "null"]},
                    "color": {"type": ["string", "null"]},
                    "width": {"type": ["number", "null"]},
                    "height": {"type": ["number", "null"]},
                    "font_size": {"type": ["number", "null"]},
                    "new_node_ref": {"type": ["string", "null"]},
                    "position": {"type": ["string", "null"], "enum": list(POSITION_KEYWORDS) + [None]},
                    "gap": {"type": ["number", "null"]},
                    "padding_top": {"type": ["number", "null"]},
                    "padding_right": {"type": ["number", "null"]},
                    "padding_bottom": {"type": ["number", "null"]},
                    "padding_left": {"type": ["number", "null"]},
                    "text_node_id": {"type": ["string", "null"]},
                    "background_node_id": {"type": ["string", "null"]},
                    "variants": {
                        "type": ["array", "null"],
                        "items": {
                            "type": "object",
                            "properties": {
                                "framework": {"type": "string", "enum": list(COPY_FRAMEWORKS)},
                                "text": {"type": "string"},
                            },
                            "required": ["framework", "text"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": [
                    "operation",
                    "node_id",
                    "new_text",
                    "color",
                    "width",
                    "height",
                    "font_size",
                    "new_node_ref",
                    "position",
                    "gap",
                    "padding_top",
                    "padding_right",
                    "padding_bottom",
                    "padding_left",
                    "text_node_id",
                    "background_node_id",
                    "variants",
                ],
                "additionalProperties": False,
            },
        },
        "unsupported": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "recommendation": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["recommendation", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["operations", "unsupported"],
    "additionalProperties": False,
}


class EditAgentError(Exception):
    """Raised when the edit-plan generation cannot be completed."""


_async_client: Optional[AsyncAnthropic] = None


def _get_client() -> AsyncAnthropic:
    global _async_client
    if _async_client is not None:
        return _async_client

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EditAgentError(
            "ANTHROPIC_API_KEY environment variable is not set; cannot call the Claude API."
        )

    _async_client = AsyncAnthropic(api_key=api_key)
    return _async_client


def _build_user_prompt(
    frame_name: str,
    nodes: List[Dict[str, Any]],
    selected_recommendations: List[Dict[str, Any]],
    business_goal: Optional[str],
    target_persona: Optional[str],
) -> str:
    return (
        f"Frame: {frame_name}\n"
        f"Business goal: {business_goal or 'Not specified.'}\n"
        f"Target persona: {target_persona or 'Not specified.'}\n\n"
        f"Nodes (JSON array):\n{json.dumps(nodes)}\n\n"
        f"Selected recommendations to apply (JSON array):\n{json.dumps(selected_recommendations)}"
    )


async def _generate_with_claude_code(user_prompt: str) -> str:
    if shutil.which(CLAUDE_CODE_BINARY) is None:
        raise EditAgentError(
            f"'{CLAUDE_CODE_BINARY}' CLI not found on PATH. Install Claude Code and run "
            "`claude login` before using CRO_VISION_BACKEND=claude_code."
        )

    command = [
        CLAUDE_CODE_BINARY,
        "-p", user_prompt,
        "--append-system-prompt", SYSTEM_PROMPT,
        "--model", CLAUDE_CODE_MODEL,
        "--output-format", "json",
        "--json-schema", json.dumps(EDIT_PLAN_SCHEMA),
    ]

    start_time = time.monotonic()
    try:
        # Run from the system temp dir, not this project's directory, so
        # Claude Code doesn't spend time discovering this project's own
        # CLAUDE.md / hooks / MCP servers on every call.
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=tempfile.gettempdir(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            process.communicate(), timeout=CLAUDE_CODE_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError as exc:
        logger.warning(
            "Claude Code CLI (edit plan) timed out after %.0fs (limit %.0fs)",
            time.monotonic() - start_time,
            CLAUDE_CODE_TIMEOUT_SECONDS,
        )
        raise EditAgentError(
            f"Claude Code CLI timed out after {CLAUDE_CODE_TIMEOUT_SECONDS:.0f}s."
        ) from exc

    logger.info("Claude Code CLI edit-plan call completed in %.1fs", time.monotonic() - start_time)

    if process.returncode != 0:
        raise EditAgentError(
            f"Claude Code CLI exited with status {process.returncode}: "
            f"{stderr.decode(errors='replace').strip()}"
        )

    try:
        cli_output = json.loads(stdout.decode())
    except json.JSONDecodeError as exc:
        raise EditAgentError(f"Claude Code CLI returned non-JSON output: {exc}") from exc

    structured_output = cli_output.get("structured_output")
    if structured_output is None:
        raise EditAgentError(
            "Claude Code CLI did not return a 'structured_output' field; got: "
            f"{json.dumps(cli_output)[:500]}"
        )

    return json.dumps(structured_output)


async def generate_edit_plan(
    frame_name: str,
    nodes: List[Dict[str, Any]],
    selected_recommendations: List[Dict[str, Any]],
    business_goal: Optional[str] = None,
    target_persona: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Produce a structured edit plan for the selected recommendations, scoped
    to `CLIENT_OPERATIONS`, referencing only node ids present in `nodes`.

    Returns:
        {"operations": [...], "unsupported": [...]} — see EDIT_PLAN_SCHEMA.

    Raises:
        EditAgentError: if the backend is misconfigured or unreachable, the
            request fails, Claude declines, or the response isn't valid JSON.
    """
    if not selected_recommendations:
        return {"operations": [], "unsupported": []}

    user_prompt = _build_user_prompt(frame_name, nodes, selected_recommendations, business_goal, target_persona)

    if CRO_VISION_BACKEND == "claude_code":
        raw_json = await _generate_with_claude_code(user_prompt)
    else:
        client = _get_client()
        try:
            response = await client.messages.create(
                model=EDIT_MODEL,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=SYSTEM_PROMPT,
                output_config={
                    "effort": "medium",
                    "format": {
                        "type": "json_schema",
                        "schema": EDIT_PLAN_SCHEMA,
                    },
                },
                messages=[{"role": "user", "content": user_prompt}],
            )
        except APIStatusError as exc:
            raise EditAgentError(f"Claude API returned an error ({exc.status_code}): {exc.message}") from exc
        except APIConnectionError as exc:
            raise EditAgentError(f"Could not reach the Claude API: {exc}") from exc

        if response.stop_reason == "refusal":
            raise EditAgentError("Claude declined to generate an edit plan for this content.")

        text_blocks = [block.text for block in response.content if block.type == "text"]
        if not text_blocks:
            raise EditAgentError("Claude returned no text content to parse as JSON.")
        raw_json = "".join(text_blocks)

    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise EditAgentError(f"Claude's response was not valid JSON: {exc}") from exc

    nodes_by_id = {str(node.get("id")): node for node in nodes}
    operations = _validate_and_filter_operations(parsed.get("operations", []), nodes_by_id)

    return {"operations": operations, "unsupported": parsed.get("unsupported", [])}


def _hex_to_rgb01(hex_str: Any) -> Optional[Tuple[float, float, float]]:
    if not isinstance(hex_str, str):
        return None
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", hex_str.strip())
    if not match:
        return None
    value = match.group(1)
    return tuple(int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _rgb01_to_hex(rgb: Tuple[float, float, float]) -> str:
    return "#" + "".join(f"{round(max(0.0, min(1.0, channel)) * 255):02x}" for channel in rgb)


def _relative_luminance(rgb: Tuple[float, float, float]) -> float:
    def linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4

    r, g, b = (linearize(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(rgb_a: Tuple[float, float, float], rgb_b: Tuple[float, float, float]) -> float:
    luminance_a = _relative_luminance(rgb_a)
    luminance_b = _relative_luminance(rgb_b)
    lighter, darker = max(luminance_a, luminance_b), min(luminance_a, luminance_b)
    return (lighter + 0.05) / (darker + 0.05)


def _fix_text_contrast(text_hex: Any, background_hex: Any, target_ratio: float) -> Optional[str]:
    """
    Returns a new "#rrggbb" hex for the text color, adjusted in HLS lightness
    (hue/saturation preserved) just far enough to reach `target_ratio` against
    `background_hex`. Returns None if either input isn't a valid solid hex, or
    the pair already meets the target (nothing to fix).
    """
    text_rgb = _hex_to_rgb01(text_hex)
    background_rgb = _hex_to_rgb01(background_hex)
    if text_rgb is None or background_rgb is None:
        return None

    if _contrast_ratio(text_rgb, background_rgb) >= target_ratio:
        return None

    hue, lightness, saturation = colorsys.rgb_to_hls(*text_rgb)
    background_luminance = _relative_luminance(background_rgb)
    # Light background -> darken the text (push lightness to 0); dark
    # background -> lighten it (push lightness to 1).
    target_lightness = 0.0 if background_luminance > 0.5 else 1.0

    def ratio_at(t: float) -> float:
        candidate_lightness = lightness + (target_lightness - lightness) * t
        candidate_rgb = colorsys.hls_to_rgb(hue, candidate_lightness, saturation)
        return _contrast_ratio(candidate_rgb, background_rgb)

    if ratio_at(1.0) < target_ratio:
        # Even the lightness extreme at this hue/saturation can't reach the
        # target (rare, very saturated colors) — fall back to pure black/white.
        pure_rgb = (0.0, 0.0, 0.0) if target_lightness == 0.0 else (1.0, 1.0, 1.0)
        if _contrast_ratio(pure_rgb, background_rgb) >= target_ratio:
            return _rgb01_to_hex(pure_rgb)
        return _rgb01_to_hex(colorsys.hls_to_rgb(hue, target_lightness, saturation))

    # Binary search for the smallest t (closest to the original color) whose
    # ratio still clears the target — ratio_at is monotonic in t by construction.
    low, high = 0.0, 1.0
    for _ in range(24):
        mid = (low + high) / 2
        if ratio_at(mid) >= target_ratio:
            high = mid
        else:
            low = mid

    final_lightness = lightness + (target_lightness - lightness) * high
    candidate_hex = _rgb01_to_hex(colorsys.hls_to_rgb(hue, final_lightness, saturation))

    # The binary search converges in continuous float space, but the result
    # is then quantized to 8-bit-per-channel hex — that rounding can land
    # the final color a hair back under target_ratio right at the boundary.
    # Nudge further toward target_lightness in small, already-quantized
    # steps until the actual hex clears the target.
    step = (target_lightness - final_lightness) and (0.005 if target_lightness > final_lightness else -0.005)
    for _ in range(20):
        if _contrast_ratio(_hex_to_rgb01(candidate_hex), background_rgb) >= target_ratio:
            break
        final_lightness = max(0.0, min(1.0, final_lightness + step))
        candidate_hex = _rgb01_to_hex(colorsys.hls_to_rgb(hue, final_lightness, saturation))

    return candidate_hex


def _resolve_fix_contrast(op: Dict[str, Any], nodes_by_id: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Turns a validated fix_contrast operation into an ordinary set_fill_color
    operation with a deterministically computed safe color, or returns None
    if it can't be resolved (missing/non-solid colors, or already compliant).
    """
    text_node = nodes_by_id.get(str(op.get("node_id")))
    background_node = nodes_by_id.get(str(op.get("background_node_id")))
    if not text_node or not background_node:
        return None

    font_size = text_node.get("font_size")
    target_ratio = (
        CONTRAST_TARGET_LARGE
        if isinstance(font_size, (int, float)) and font_size >= LARGE_TEXT_FONT_SIZE
        else CONTRAST_TARGET_NORMAL
    )

    fixed_hex = _fix_text_contrast(text_node.get("fill_color"), background_node.get("fill_color"), target_ratio)
    if fixed_hex is None:
        return None

    return {"operation": "set_fill_color", "node_id": op["node_id"], "color": fixed_hex}


def _validate_and_filter_operations(
    operations: List[Dict[str, Any]], nodes_by_id: Dict[str, Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    Defensive pass over the model's operation list, in order:

    - duplicate_node / add_text_node must anchor to a real, known node_id,
      and must declare a new_node_ref — otherwise dropped.
    - create_copy_variants must anchor to a real, known node_id, and declare
      exactly 3 well-formed variants (valid framework, non-empty text) —
      otherwise dropped. If text_node_id is set it must also be a known id.
    - fix_contrast must reference two real, known node ids; it is resolved
      into a set_fill_color operation (or dropped) via _resolve_fix_contrast
      and never appears in the output under its own name.
    - The remaining edit operations may target a real known_id, a bare
      new_node_ref declared by an EARLIER operation in this same list, or
      "ref::original_id" where ref was declared earlier — anything else
      (an unknown id, a real-looking id that was never sent, or a ref used
      before its declaring operation) is dropped.

    This guards against both outright hallucination and declare-after-use
    ordering mistakes, either of which would otherwise reach code.ts as an
    unresolvable reference.
    """
    known_ids = set(nodes_by_id.keys())
    declared_refs: "set[str]" = set()
    valid_operations: List[Dict[str, Any]] = []

    for op in operations:
        operation_type = op.get("operation")
        node_id = op.get("node_id")

        if operation_type in CREATION_OPERATIONS:
            new_ref = op.get("new_node_ref")
            if node_id in known_ids and new_ref:
                valid_operations.append(op)
                declared_refs.add(new_ref)
            continue

        if operation_type == "create_copy_variants":
            variants = op.get("variants")
            text_node_id = op.get("text_node_id")
            has_valid_variants = (
                isinstance(variants, list)
                and len(variants) == 3
                and all(
                    isinstance(v, dict)
                    and v.get("framework") in COPY_FRAMEWORKS
                    and isinstance(v.get("text"), str)
                    and v.get("text").strip()
                    for v in variants
                )
            )
            if node_id in known_ids and has_valid_variants and (text_node_id is None or text_node_id in known_ids):
                valid_operations.append(op)
            continue

        if operation_type == "fix_contrast":
            if node_id in known_ids and op.get("background_node_id") in known_ids:
                resolved = _resolve_fix_contrast(op, nodes_by_id)
                if resolved is not None:
                    valid_operations.append(resolved)
            continue

        if node_id in known_ids:
            valid_operations.append(op)
            continue

        if isinstance(node_id, str) and "::" in node_id:
            ref_part = node_id.split("::", 1)[0]
            if ref_part in declared_refs:
                valid_operations.append(op)
            continue

        if node_id in declared_refs:
            valid_operations.append(op)

    return valid_operations
