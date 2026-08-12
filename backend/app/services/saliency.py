"""
Algorithmic mock of a visual-attention / eye-tracking saliency model.

This module does NOT run a trained saliency network. It approximates one
with classic, explainable computer-vision signals — edge density and local
contrast, weighted by a positional "F-pattern" prior that mirrors the
top-left / top-row reading bias repeatedly observed in real eye-tracking
studies of web pages — and renders the result as a continuous, colormapped
PNG overlay (transparent -> green -> yellow -> orange -> red), matching the
classic look of published eye-tracking heatmaps rather than a scatter of
discrete circles.

The density estimate is computed at a fixed small working resolution
(see WORKING_TARGET_WIDTH) and then upsampled with cubic interpolation, so
compute cost and blob proportions stay consistent whether the input is a
single hero section (~1440x900) or an entire scrolling page with a dozen
stacked sections (~1440x11000+).

An optional persona slug (see PERSONA_PROFILES) reweights the same
heuristic — edge/contrast balance, positional bias, and concentration
gamma — to approximate how a given audience scans a page (e.g. a mobile
shopper skimming for buttons vs. a corporate buyer reading methodically).

--------------------------------------------------------------------------
Dropping in a real model (e.g. DeepGaze II) later:
--------------------------------------------------------------------------
1. Obtain DeepGaze II weights (e.g. via the `deepgaze_pytorch` package or an
   exported ONNX file) and load them once at process startup, not per
   request:

       import onnxruntime as ort
       _DEEPGAZE_SESSION = ort.InferenceSession("deepgaze2e.onnx")

2. Replace `_compute_density_map()` below with a forward pass that produces
   a dense saliency map (DeepGaze II outputs a single-channel log-density
   map at the input image's resolution). If the model doesn't itself support
   persona conditioning, apply the profile's positional bias as a
   post-processing step on its output instead of folding it into the forward
   pass:

       saliency_map = _DEEPGAZE_SESSION.run(None, {"image": preprocessed})[0]

3. Feed that dense map into `_normalize_density()` / `_apply_heat_colormap()`
   in place of the hand-rolled edge/contrast/positional-bias computation —
   both already operate on a plain float array, so no other changes needed.
4. Keep `generate_heatmap_overlay()`'s signature and return type (PNG bytes,
   RGBA, same width/height as the input image) unchanged so `main.py` and
   the rest of the pipeline require no changes.
--------------------------------------------------------------------------
"""

from dataclasses import dataclass

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter

# The density map is estimated at a small working resolution (anchored to
# this target width, height following the source aspect ratio) so compute
# cost and blob proportions stay consistent regardless of the input image's
# actual size — a single screen and an entire scrolling page both get
# density estimated at comparable relative detail.
WORKING_TARGET_WIDTH = 400.0
MAX_WORKING_HEIGHT = 6000

# Local neighborhood size (as a fraction of the working width) used to
# compute edge density and local contrast around each working-resolution
# pixel.
LOCAL_KERNEL_RATIO = 0.025
MIN_LOCAL_KERNEL = 3
MAX_LOCAL_KERNEL = 31

# Gaussian blur sigma (as a fraction of working width) applied to the raw
# density field to produce soft, blended blobs instead of sharp cell edges —
# this is what gives the continuous "kernel density estimate" look.
BLUR_SIGMA_RATIO = 0.12


@dataclass(frozen=True)
class PersonaProfile:
    """
    Reweights the attention heuristic to approximate how a given audience
    persona scans a page. These are explainable heuristic adjustments, not
    outputs of a trained per-persona model:

    - edge_weight / contrast_weight: edge_weight pulls toward dense,
      stroke-rich detail (paragraphs of text, fine UI chrome — many small
      Canny edges); contrast_weight pulls toward strong flat color blocks
      and boundaries (buttons, banners, hero images), which register as a
      single strong local-variance spike rather than many small edges.
    - row_bias / col_bias: strength of the top-left "F-pattern" positional
      prior — higher means attention decays faster moving down/right.
    - gamma: concentration curve applied after normalization — higher
      values narrow attention onto fewer, sharper hotspots; lower values
      spread it more evenly across the page.
    - kernel_scale: multiplier on the local neighborhood size used to
      compute edge/contrast signal. Above 1.0, fine detail (small text
      characters) gets smoothed away and only large bold shapes register —
      approximating a skim-reader. Below 1.0, fine detail is preserved —
      approximating someone reading dense text closely.
    """

    slug: str
    label: str
    description: str
    edge_weight: float
    contrast_weight: float
    row_bias: float
    col_bias: float
    gamma: float
    kernel_scale: float = 1.0


DEFAULT_PERSONA_SLUG = "general"

PERSONA_PROFILES: dict[str, PersonaProfile] = {
    "general": PersonaProfile(
        slug="general",
        label="General visitor",
        description="No specific persona bias — balanced bottom-up visual weighting.",
        edge_weight=0.6,
        contrast_weight=0.4,
        row_bias=0.30,
        col_bias=0.15,
        gamma=1.6,
    ),
    "impatient_mobile_shopper": PersonaProfile(
        slug="impatient_mobile_shopper",
        label="Impatient Mobile Shopper",
        description=(
            "Scans fast and skims rather than reads; drawn to bold shapes, buttons, and "
            "imagery over dense text, with attention narrowing quickly to the very top "
            "of the page."
        ),
        edge_weight=0.22,
        contrast_weight=0.78,
        row_bias=0.48,
        col_bias=0.08,
        gamma=2.1,
        kernel_scale=2.5,
    ),
    "analytical_corporate_buyer": PersonaProfile(
        slug="analytical_corporate_buyer",
        label="Analytical Corporate Buyer",
        description=(
            "Reads methodically across the full width of the page and weighs dense, "
            "information-rich content rather than skipping to visuals; attention stays "
            "distributed rather than concentrating on a single hotspot."
        ),
        edge_weight=0.65,
        contrast_weight=0.35,
        row_bias=0.10,
        col_bias=0.04,
        gamma=1.15,
        kernel_scale=0.75,
    ),
}


def resolve_persona(persona: str | None) -> PersonaProfile:
    """Falls back to the general profile for None or an unrecognized slug."""
    if persona is None:
        return PERSONA_PROFILES[DEFAULT_PERSONA_SLUG]
    return PERSONA_PROFILES.get(persona, PERSONA_PROFILES[DEFAULT_PERSONA_SLUG])


# Figma's figma.createImage() (used to bring this overlay back in as an
# image fill) rejects images larger than 4096px on either side. The overlay
# is downscaled to fit this before encoding when needed; a soft blurred
# gradient loses nothing visible when Figma's IMAGE fill (scaleMode: FILL)
# stretches it back up to cover the full frame, so this is purely an output
# cap and never affects the density estimation itself.
MAX_OVERLAY_DIMENSION = 4096

# Density normalization: values are rescaled against these percentiles
# (rather than raw min/max) so a handful of outlier pixels can't wash out
# the whole map, then raised to the profile's gamma to concentrate color at
# genuine hotspots instead of smearing it across the whole frame.
NORMALIZE_LOW_PERCENTILE = 50.0
NORMALIZE_HIGH_PERCENTILE = 99.5

# Color stops for the heat colormap, as (normalized value, (R, G, B, A)).
# Mirrors the classic transparent -> green -> yellow -> orange -> red look
# of published eye-tracking heatmaps.
COLOR_STOPS = (
    (0.00, (0, 0, 0, 0)),
    (0.15, (0, 255, 0, 60)),
    (0.35, (0, 255, 0, 140)),
    (0.55, (255, 255, 0, 180)),
    (0.75, (255, 165, 0, 210)),
    (1.00, (255, 0, 0, 235)),
)


class SaliencyError(Exception):
    """Raised when the input image cannot be decoded or scored."""


def _decode_image(image_bytes: bytes) -> np.ndarray:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise SaliencyError("Could not decode image bytes as a raster image (PNG/JPEG).")
    return image


def _odd_kernel_size(value: float) -> int:
    size = int(round(value))
    size = max(MIN_LOCAL_KERNEL, min(size, MAX_LOCAL_KERNEL))
    return size if size % 2 == 1 else size + 1


def _compute_working_size(width: int, height: int) -> tuple[int, int]:
    """
    Downscale anchored to WORKING_TARGET_WIDTH, preserving aspect ratio, so a
    tall multi-section page gets proportionally more working rows than a
    single screen rather than being squashed into the same fixed grid.
    Clamped by MAX_WORKING_HEIGHT to bound worst-case compute on extreme
    selections, adjusting both dimensions together to keep the aspect ratio.
    """
    scale = min(1.0, WORKING_TARGET_WIDTH / width)
    work_w = max(1, int(round(width * scale)))
    work_h = max(1, int(round(height * scale)))

    if work_h > MAX_WORKING_HEIGHT:
        extra_scale = MAX_WORKING_HEIGHT / work_h
        work_h = MAX_WORKING_HEIGHT
        work_w = max(1, int(round(work_w * extra_scale)))

    return work_w, work_h


def _compute_density_map(image: np.ndarray, work_w: int, work_h: int, profile: PersonaProfile) -> np.ndarray:
    """
    Estimate a continuous 0..1+ attention density field at working
    resolution, combining edge density, local contrast, and a positional
    F-pattern prior — each weighted per the given persona profile — then
    smoothing into soft overlapping blobs.
    """
    small = cv2.resize(image, (work_w, work_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    kernel_size = _odd_kernel_size(work_w * LOCAL_KERNEL_RATIO * profile.kernel_scale)

    edges = cv2.Canny(small, 50, 150).astype(np.float32) / 255.0
    edge_density = cv2.boxFilter(edges, ddepth=-1, ksize=(kernel_size, kernel_size))

    mean = cv2.boxFilter(gray, ddepth=-1, ksize=(kernel_size, kernel_size))
    mean_of_square = cv2.boxFilter(gray * gray, ddepth=-1, ksize=(kernel_size, kernel_size))
    variance = np.clip(mean_of_square - mean * mean, 0.0, None)
    local_contrast = np.sqrt(variance) / 128.0

    raw = (profile.edge_weight * edge_density) + (profile.contrast_weight * local_contrast)

    row_positions = np.linspace(0.0, 1.0, work_h, dtype=np.float32).reshape(-1, 1)
    col_positions = np.linspace(0.0, 1.0, work_w, dtype=np.float32).reshape(1, -1)
    positional_bias = (1.0 - row_positions * profile.row_bias) * (1.0 - col_positions * profile.col_bias)
    raw = raw * positional_bias

    sigma = max(1.0, BLUR_SIGMA_RATIO * work_w)
    return gaussian_filter(raw, sigma=sigma)


def _compute_output_size(width: int, height: int) -> tuple[int, int]:
    """
    Clamps (width, height) to MAX_OVERLAY_DIMENSION per side, preserving
    aspect ratio, so the encoded overlay stays within what
    figma.createImage() accepts. Returns the input unchanged when both
    dimensions already fit.
    """
    scale = min(1.0, MAX_OVERLAY_DIMENSION / width, MAX_OVERLAY_DIMENSION / height)
    if scale >= 1.0:
        return width, height
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _normalize_density(density: np.ndarray, profile: PersonaProfile) -> np.ndarray:
    low, high = np.percentile(density, [NORMALIZE_LOW_PERCENTILE, NORMALIZE_HIGH_PERCENTILE])
    denominator = max(float(high - low), 1e-6)
    normalized = np.clip((density - low) / denominator, 0.0, 1.0)
    return np.power(normalized, profile.gamma, dtype=np.float32)


def _apply_heat_colormap(normalized: np.ndarray) -> np.ndarray:
    """Maps a 0..1 density field to a BGRA image via COLOR_STOPS, vectorized."""
    stop_positions = np.array([stop[0] for stop in COLOR_STOPS], dtype=np.float32)
    stop_r = np.array([stop[1][0] for stop in COLOR_STOPS], dtype=np.float32)
    stop_g = np.array([stop[1][1] for stop in COLOR_STOPS], dtype=np.float32)
    stop_b = np.array([stop[1][2] for stop in COLOR_STOPS], dtype=np.float32)
    stop_a = np.array([stop[1][3] for stop in COLOR_STOPS], dtype=np.float32)

    flat = normalized.flatten()
    red = np.interp(flat, stop_positions, stop_r)
    green = np.interp(flat, stop_positions, stop_g)
    blue = np.interp(flat, stop_positions, stop_b)
    alpha = np.interp(flat, stop_positions, stop_a)

    height, width = normalized.shape
    bgra = np.zeros((height, width, 4), dtype=np.uint8)
    bgra[..., 0] = blue.reshape(height, width).astype(np.uint8)
    bgra[..., 1] = green.reshape(height, width).astype(np.uint8)
    bgra[..., 2] = red.reshape(height, width).astype(np.uint8)
    bgra[..., 3] = alpha.reshape(height, width).astype(np.uint8)
    return bgra


def generate_heatmap_overlay(image_bytes: bytes, persona: str | None = None) -> bytes:
    """
    Simulate a continuous eye-tracking attention heatmap for the given
    raster image, rendered as a transparent PNG overlay ready to be
    composited directly on top of the original design (transparent where
    attention is low, blending through green -> yellow -> orange -> red as
    attention increases).

    The overlay's pixel dimensions match the input image's aspect ratio and
    are identical to it unless the input exceeds MAX_OVERLAY_DIMENSION on
    either side, in which case the overlay is downscaled proportionally
    (see _compute_output_size()) — the caller is expected to composite/fill
    it to the target's actual size regardless of the overlay's own pixel
    dimensions (e.g. via Figma's IMAGE paint with scaleMode: "FILL").

    Args:
        image_bytes: Raw encoded image bytes (PNG/JPEG), already base64-decoded.
        persona: Optional persona slug (see PERSONA_PROFILES) reweighting how
            attention is distributed. Falls back to the general profile for
            None or an unrecognized slug.

    Returns:
        PNG-encoded bytes (RGBA).

    Raises:
        SaliencyError: if the image cannot be decoded, is degenerate (zero
            width/height), or the result cannot be PNG-encoded.
    """
    image = _decode_image(image_bytes)
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        raise SaliencyError("Decoded image has zero width or height.")

    profile = resolve_persona(persona)

    work_w, work_h = _compute_working_size(width, height)
    density = _compute_density_map(image, work_w, work_h, profile)
    normalized = _normalize_density(density, profile)

    out_w, out_h = _compute_output_size(width, height)
    normalized_full = cv2.resize(normalized, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    normalized_full = np.clip(normalized_full, 0.0, 1.0)

    overlay_bgra = _apply_heat_colormap(normalized_full)

    ok, buffer = cv2.imencode(".png", overlay_bgra)
    if not ok:
        raise SaliencyError("Failed to encode the heatmap overlay as PNG.")

    return buffer.tobytes()
