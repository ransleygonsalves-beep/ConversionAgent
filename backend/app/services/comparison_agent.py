"""
Vision-based A/B design comparison powered by Claude.

Sends TWO exported Figma frames (as base64 PNGs) to Claude in a single
multimodal call, along with a structured prompt instructing it to act as an
elite CRO expert holistically comparing both designs, and returns a
validated JSON payload declaring a winner with reasoning plus per-design
strengths/weaknesses.

Same two backends as cro_agent.py, selected via the CRO_VISION_BACKEND env
var ("api" or "claude_code") — see that module's docstring for the full
rationale and the internal/personal-use caveat on the claude_code path.
"""

import asyncio
import base64
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

from anthropic import APIConnectionError, APIStatusError, AsyncAnthropic

logger = logging.getLogger("conversionagent.comparison_agent")

CRO_VISION_BACKEND = os.environ.get("CRO_VISION_BACKEND", "api").strip().lower()

COMPARISON_MODEL = "claude-sonnet-5"
MAX_OUTPUT_TOKENS = 4096

CLAUDE_CODE_BINARY = "claude"
CLAUDE_CODE_MODEL = os.environ.get("CLAUDE_CODE_MODEL", "sonnet")
CLAUDE_CODE_TIMEOUT_SECONDS = float(os.environ.get("CLAUDE_CODE_TIMEOUT_SECONDS", "240"))

SYSTEM_PROMPT = """You are an elite Conversion Rate Optimization (CRO) expert with two decades of \
experience running A/B tests on high-traffic landing pages, product screens, and checkout flows for \
Fortune 500 e-commerce and SaaS companies.

You will be shown two competing UI designs — Design A and Design B — exported from a Figma file. \
Compare them holistically and rigorously across:

1. Visual hierarchy — which design guides the eye toward the primary conversion action more effectively?
2. Friction — which design has fewer/lighter obstacles (unclear labels, competing CTAs, low-contrast \
text, missing trust signals, clutter)?
3. Cognitive load — which design lets the viewer act with less mental effort?

Declare a winner: "A", "B", or "tie" only if the two are genuinely comparable with no meaningful edge \
either way — do not default to "tie" to avoid taking a position; only use it when truly warranted. \
Explain your reasoning concretely, citing what is actually visible in each design — do not invent \
elements that are not present. List specific strengths and weaknesses for each design independently, \
not just relative to the other.

Respond only with the structured JSON your output schema requires."""

USER_PROMPT_TEMPLATE = """Compare Design A and Design B for conversion rate optimization and declare a winner.

Business goal: {business_goal}
Target persona: {target_persona}

Identify:
- winner: "A", "B", or "tie"
- confidence: how confident you are in that call ("low", "medium", "high")
- reasoning: a concrete, specific explanation of why the winner will yield higher conversions, sales, \
or inquiries than the other design (2-4 sentences)
- frame_a_strengths / frame_a_weaknesses: specific observations about Design A on its own
- frame_b_strengths / frame_b_weaknesses: specific observations about Design B on its own"""

COMPARISON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "reasoning": {"type": "string"},
        "frame_a_strengths": {"type": "array", "items": {"type": "string"}},
        "frame_a_weaknesses": {"type": "array", "items": {"type": "string"}},
        "frame_b_strengths": {"type": "array", "items": {"type": "string"}},
        "frame_b_weaknesses": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "winner",
        "confidence",
        "reasoning",
        "frame_a_strengths",
        "frame_a_weaknesses",
        "frame_b_strengths",
        "frame_b_weaknesses",
    ],
    "additionalProperties": False,
}


class ComparisonAgentError(Exception):
    """Raised when the Claude vision comparison cannot be completed."""


_async_client: Optional[AsyncAnthropic] = None


def _get_client() -> AsyncAnthropic:
    global _async_client
    if _async_client is not None:
        return _async_client

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ComparisonAgentError(
            "ANTHROPIC_API_KEY environment variable is not set; cannot call the Claude API."
        )

    _async_client = AsyncAnthropic(api_key=api_key)
    return _async_client


def _build_user_prompt(business_goal: Optional[str], target_persona: Optional[str]) -> str:
    return USER_PROMPT_TEMPLATE.format(
        business_goal=business_goal or "Not specified — infer a reasonable default goal from the UIs.",
        target_persona=target_persona or "Not specified — assume a general first-time visitor.",
    )


async def _compare_with_claude_code(
    frame_a_image_base64: str,
    frame_b_image_base64: str,
    business_goal: Optional[str],
    target_persona: Optional[str],
) -> str:
    """
    Runs the same comparison via a local, non-interactive Claude Code CLI
    invocation (`claude -p`), using an already-authenticated Claude
    subscription session rather than separate API credits. See
    cro_agent.py's module docstring for when this is/isn't appropriate.
    """
    if shutil.which(CLAUDE_CODE_BINARY) is None:
        raise ComparisonAgentError(
            f"'{CLAUDE_CODE_BINARY}' CLI not found on PATH. Install Claude Code and run "
            "`claude login` before using CRO_VISION_BACKEND=claude_code."
        )

    frame_a_bytes = base64.b64decode(frame_a_image_base64)
    frame_b_bytes = base64.b64decode(frame_b_image_base64)

    with tempfile.NamedTemporaryFile(suffix="_a.png", delete=False) as tmp_a:
        tmp_a.write(frame_a_bytes)
        frame_a_path = Path(tmp_a.name).resolve()
    with tempfile.NamedTemporaryFile(suffix="_b.png", delete=False) as tmp_b:
        tmp_b.write(frame_b_bytes)
        frame_b_path = Path(tmp_b.name).resolve()

    try:
        user_prompt = (
            f"{_build_user_prompt(business_goal, target_persona)}\n\n"
            f"Design A is the image at this file path: {frame_a_path}\n"
            f"Design B is the image at this file path: {frame_b_path}"
        )

        command = [
            CLAUDE_CODE_BINARY,
            "-p", user_prompt,
            "--append-system-prompt", SYSTEM_PROMPT,
            "--allowedTools", "Read",
            "--model", CLAUDE_CODE_MODEL,
            "--output-format", "json",
            "--json-schema", json.dumps(COMPARISON_SCHEMA),
        ]

        start_time = time.monotonic()
        try:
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
                "Claude Code CLI (comparison) timed out after %.0fs (limit %.0fs)",
                time.monotonic() - start_time,
                CLAUDE_CODE_TIMEOUT_SECONDS,
            )
            raise ComparisonAgentError(
                f"Claude Code CLI timed out after {CLAUDE_CODE_TIMEOUT_SECONDS:.0f}s."
            ) from exc

        logger.info("Claude Code CLI comparison call completed in %.1fs", time.monotonic() - start_time)

        if process.returncode != 0:
            raise ComparisonAgentError(
                f"Claude Code CLI exited with status {process.returncode}: "
                f"{stderr.decode(errors='replace').strip()}"
            )

        try:
            cli_output = json.loads(stdout.decode())
        except json.JSONDecodeError as exc:
            raise ComparisonAgentError(f"Claude Code CLI returned non-JSON output: {exc}") from exc

        structured_output = cli_output.get("structured_output")
        if structured_output is None:
            raise ComparisonAgentError(
                "Claude Code CLI did not return a 'structured_output' field; got: "
                f"{json.dumps(cli_output)[:500]}"
            )

        return json.dumps(structured_output)
    finally:
        frame_a_path.unlink(missing_ok=True)
        frame_b_path.unlink(missing_ok=True)


async def generate_comparison(
    frame_a_image_base64: str,
    frame_b_image_base64: str,
    business_goal: Optional[str] = None,
    target_persona: Optional[str] = None,
) -> str:
    """
    Produce a structured A/B comparison of two UI frame images, via
    whichever backend CRO_VISION_BACKEND selects.

    Args:
        frame_a_image_base64: Base64-encoded PNG for Design A (no `data:` prefix).
        frame_b_image_base64: Base64-encoded PNG for Design B (no `data:` prefix).
        business_goal: Optional free-text business goal to ground the comparison.
        target_persona: Optional free-text description of the target user persona.

    Returns:
        A structured JSON string matching COMPARISON_SCHEMA.

    Raises:
        ComparisonAgentError: if the backend is misconfigured or unreachable,
            the request fails, Claude declines, or the response isn't valid JSON.
    """
    if CRO_VISION_BACKEND == "claude_code":
        return await _compare_with_claude_code(
            frame_a_image_base64, frame_b_image_base64, business_goal, target_persona
        )

    client = _get_client()
    user_prompt = _build_user_prompt(business_goal, target_persona)

    try:
        response = await client.messages.create(
            model=COMPARISON_MODEL,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=SYSTEM_PROMPT,
            output_config={
                "effort": "medium",
                "format": {
                    "type": "json_schema",
                    "schema": COMPARISON_SCHEMA,
                },
            },
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Design A:"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": frame_a_image_base64,
                            },
                        },
                        {"type": "text", "text": "Design B:"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": frame_b_image_base64,
                            },
                        },
                        {"type": "text", "text": user_prompt},
                    ],
                }
            ],
        )
    except APIStatusError as exc:
        raise ComparisonAgentError(f"Claude API returned an error ({exc.status_code}): {exc.message}") from exc
    except APIConnectionError as exc:
        raise ComparisonAgentError(f"Could not reach the Claude API: {exc}") from exc

    if response.stop_reason == "refusal":
        raise ComparisonAgentError(
            "Claude declined to compare these images. This can happen for content-policy reasons; "
            "try different frames or remove any sensitive content."
        )

    text_blocks = [block.text for block in response.content if block.type == "text"]
    if not text_blocks:
        raise ComparisonAgentError("Claude returned no text content to parse as JSON.")

    raw_json = "".join(text_blocks)

    try:
        json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ComparisonAgentError(f"Claude's response was not valid JSON: {exc}") from exc

    return raw_json
