"""
ConversionAgent backend — FastAPI service that runs predictive conversion
analysis and eye-tracking heuristics against Figma frame exports.

Endpoints:
    POST /api/analyze — accepts a base64-encoded frame image plus optional
        business context, and returns both an algorithmic eye-tracking
        heatmap and a Claude-generated CRO analysis.
"""

import asyncio
import base64
import binascii
import json
import logging
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.services import comparison_agent, cro_agent, edit_agent, saliency
from app.services.comparison_agent import ComparisonAgentError
from app.services.cro_agent import CROAnalysisError
from app.services.edit_agent import EditAgentError
from app.services.saliency import SaliencyError

logger = logging.getLogger("conversionagent")
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="ConversionAgent API",
    description="Predictive conversion analysis and eye-tracking heuristics for Figma frames.",
    version="1.0.0",
)

# The Figma plugin UI runs inside a sandboxed iframe with an opaque/null
# origin, so an explicit allowlist can't match it — allow all origins.
# allow_credentials must stay False when allow_origins is "*" (the CORS
# spec forbids combining a wildcard origin with credentialed requests).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded PNG image of the exported Figma frame.")
    business_goal: Optional[str] = Field(
        default=None, description="Optional business goal context, e.g. 'increase signups'."
    )
    target_persona: Optional[str] = Field(
        default=None, description="Optional human-readable target persona context sent to the CRO prompt, e.g. 'Impatient Mobile Shopper'."
    )
    persona: Optional[str] = Field(
        default=None,
        description=(
            "Optional persona slug (see GET /api/personas) that reweights the attention "
            "heatmap heuristic itself, e.g. 'impatient_mobile_shopper'. Falls back to the "
            "general profile for an unrecognized slug."
        ),
    )
    frame_name: Optional[str] = Field(default=None, description="Name of the source Figma frame.")
    width: Optional[float] = Field(default=None, description="Frame width in pixels, if known.")
    height: Optional[float] = Field(default=None, description="Frame height in pixels, if known.")


class PersonaOption(BaseModel):
    slug: str
    label: str
    description: str


class AnalyzeResponse(BaseModel):
    frame_name: Optional[str] = None
    heatmap_image: Optional[str] = Field(
        default=None,
        description=(
            "Base64-encoded RGBA PNG, same pixel dimensions as the source frame, "
            "to be composited directly on top of it as a continuous heatmap overlay."
        ),
    )
    heatmap_error: Optional[str] = None
    cro_analysis: Optional[Dict[str, Any]] = None
    cro_analysis_error: Optional[str] = None


class NodeInfo(BaseModel):
    id: str
    name: str
    type: str
    x: float
    y: float
    width: float
    height: float
    characters: Optional[str] = None
    font_size: Optional[float] = None
    fill_color: Optional[str] = None


class SelectedRecommendation(BaseModel):
    recommendation: str
    rationale: str
    expected_impact: str


class EditPlanRequest(BaseModel):
    frame_name: str = Field(..., description="Name of the Figma frame the node tree was read from.")
    nodes: List[NodeInfo] = Field(..., description="Flattened node tree of the frame being edited.")
    selected_recommendations: List[SelectedRecommendation] = Field(
        ..., description="The recommendations the user checked off in the plugin UI."
    )
    business_goal: Optional[str] = None
    target_persona: Optional[str] = None


class CopyVariantModel(BaseModel):
    framework: str
    text: str


class EditOperationModel(BaseModel):
    operation: str
    node_id: str
    new_text: Optional[str] = None
    color: Optional[str] = None
    width: Optional[float] = None
    height: Optional[float] = None
    font_size: Optional[float] = None
    new_node_ref: Optional[str] = None
    position: Optional[str] = None
    gap: Optional[float] = None
    padding_top: Optional[float] = None
    padding_right: Optional[float] = None
    padding_bottom: Optional[float] = None
    padding_left: Optional[float] = None
    text_node_id: Optional[str] = None
    variants: Optional[List[CopyVariantModel]] = None


class UnsupportedRecommendation(BaseModel):
    recommendation: str
    reason: str


class EditPlanResponse(BaseModel):
    operations: List[EditOperationModel] = Field(default_factory=list)
    unsupported: List[UnsupportedRecommendation] = Field(default_factory=list)
    error: Optional[str] = None


class CompareRequest(BaseModel):
    frame_a_name: str = Field(..., description="Name of the first Figma frame/component being compared.")
    frame_a_image: str = Field(..., description="Base64-encoded PNG image of Design A.")
    frame_b_name: str = Field(..., description="Name of the second Figma frame/component being compared.")
    frame_b_image: str = Field(..., description="Base64-encoded PNG image of Design B.")
    business_goal: Optional[str] = None
    target_persona: Optional[str] = None


class ComparisonResponse(BaseModel):
    winner: Optional[str] = None
    confidence: Optional[str] = None
    reasoning: Optional[str] = None
    frame_a_strengths: List[str] = Field(default_factory=list)
    frame_a_weaknesses: List[str] = Field(default_factory=list)
    frame_b_strengths: List[str] = Field(default_factory=list)
    frame_b_weaknesses: List[str] = Field(default_factory=list)
    error: Optional[str] = None


def _strip_data_url_prefix(image_b64: str) -> str:
    if image_b64.strip().startswith("data:") and "," in image_b64:
        return image_b64.split(",", 1)[1]
    return image_b64


def _decode_base64_image(image_b64: str) -> bytes:
    cleaned = _strip_data_url_prefix(image_b64)
    try:
        return base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {exc}") from exc


@app.get("/health")
async def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/personas", response_model=List[PersonaOption])
async def list_personas() -> List[PersonaOption]:
    return [
        PersonaOption(slug=profile.slug, label=profile.label, description=profile.description)
        for profile in saliency.PERSONA_PROFILES.values()
    ]


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_frame(payload: AnalyzeRequest) -> AnalyzeResponse:
    cleaned_image_b64 = _strip_data_url_prefix(payload.image)
    image_bytes = _decode_base64_image(payload.image)

    # Run the CPU-bound heatmap heuristic and the network-bound Claude call
    # concurrently. Each is wrapped so a failure in one never prevents the
    # other's result from reaching the client.
    heatmap_task = asyncio.to_thread(saliency.generate_heatmap_overlay, image_bytes, payload.persona)
    cro_task = cro_agent.analyze_with_claude(
        image_base64=cleaned_image_b64,
        business_goal=payload.business_goal,
        target_persona=payload.target_persona,
    )

    heatmap_result, cro_result = await asyncio.gather(
        heatmap_task, cro_task, return_exceptions=True
    )

    response = AnalyzeResponse(frame_name=payload.frame_name)

    if isinstance(heatmap_result, BaseException):
        if isinstance(heatmap_result, SaliencyError):
            logger.warning("Saliency heuristic failed: %s", heatmap_result)
            response.heatmap_error = str(heatmap_result)
        else:
            logger.exception("Unexpected error computing saliency map", exc_info=heatmap_result)
            response.heatmap_error = "Unexpected error computing the attention heatmap."
    else:
        response.heatmap_image = base64.b64encode(heatmap_result).decode("ascii")

    if isinstance(cro_result, BaseException):
        if isinstance(cro_result, CROAnalysisError):
            logger.warning("CRO analysis failed: %s", cro_result)
            response.cro_analysis_error = str(cro_result)
        else:
            logger.exception("Unexpected error during CRO analysis", exc_info=cro_result)
            response.cro_analysis_error = "Unexpected error during CRO analysis."
    else:
        try:
            response.cro_analysis = json.loads(cro_result)
        except json.JSONDecodeError as exc:
            logger.exception("CRO analysis returned malformed JSON")
            response.cro_analysis_error = f"CRO analysis returned malformed JSON: {exc}"

    return response


@app.post("/api/edit-plan", response_model=EditPlanResponse)
async def generate_edit_plan(payload: EditPlanRequest) -> EditPlanResponse:
    try:
        plan = await edit_agent.generate_edit_plan(
            frame_name=payload.frame_name,
            nodes=[node.model_dump() for node in payload.nodes],
            selected_recommendations=[rec.model_dump() for rec in payload.selected_recommendations],
            business_goal=payload.business_goal,
            target_persona=payload.target_persona,
        )
    except EditAgentError as exc:
        logger.warning("Edit plan generation failed: %s", exc)
        return EditPlanResponse(error=str(exc))

    return EditPlanResponse(
        operations=[EditOperationModel(**op) for op in plan["operations"]],
        unsupported=[UnsupportedRecommendation(**item) for item in plan["unsupported"]],
    )


@app.post("/api/compare", response_model=ComparisonResponse)
async def compare_frames(payload: CompareRequest) -> ComparisonResponse:
    try:
        raw_json = await comparison_agent.generate_comparison(
            frame_a_image_base64=_strip_data_url_prefix(payload.frame_a_image),
            frame_b_image_base64=_strip_data_url_prefix(payload.frame_b_image),
            business_goal=payload.business_goal,
            target_persona=payload.target_persona,
        )
    except ComparisonAgentError as exc:
        logger.warning("Comparison generation failed: %s", exc)
        return ComparisonResponse(error=str(exc))

    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        logger.exception("Comparison result was not valid JSON")
        return ComparisonResponse(error=f"Comparison result was not valid JSON: {exc}")

    return ComparisonResponse(**parsed)
