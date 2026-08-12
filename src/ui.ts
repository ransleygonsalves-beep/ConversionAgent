import type {
  CROAnalysis,
  EditOperation,
  ExportedFrame,
  PluginMessage,
  Recommendation,
  SerializedNode,
  UIMessage,
} from "./messages";

interface BackendAnalyzeResponse {
  frame_name?: string | null;
  heatmap_image?: string | null;
  heatmap_error?: string | null;
  cro_analysis?: CROAnalysis | null;
  cro_analysis_error?: string | null;
}

interface PersonaOption {
  slug: string;
  label: string;
  description: string;
}

interface UnsupportedRecommendation {
  recommendation: string;
  reason: string;
}

interface EditPlanResponse {
  operations: EditOperation[];
  unsupported: UnsupportedRecommendation[];
  error?: string | null;
}

interface ComparisonResponse {
  winner?: "A" | "B" | "tie" | null;
  confidence?: string | null;
  reasoning?: string | null;
  frame_a_strengths: string[];
  frame_a_weaknesses: string[];
  frame_b_strengths: string[];
  frame_b_weaknesses: string[];
  error?: string | null;
}

// Local test backend for manual QA. Replace with your real deployed backend before shipping.
const BACKEND_BASE_URL = "http://127.0.0.1:8811";
const BACKEND_ENDPOINT = `${BACKEND_BASE_URL}/api/analyze`;
const PERSONAS_ENDPOINT = `${BACKEND_BASE_URL}/api/personas`;
const EDIT_PLAN_ENDPOINT = `${BACKEND_BASE_URL}/api/edit-plan`;
const COMPARE_ENDPOINT = `${BACKEND_BASE_URL}/api/compare`;

function getElement<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) {
    throw new Error(`Missing required element: #${id}`);
  }
  return element as T;
}

const analyzeButton = getElement<HTMLButtonElement>("analyze-button");
const statusEl = getElement<HTMLParagraphElement>("status");
const previewEl = getElement<HTMLDivElement>("preview");
const businessGoalInput = getElement<HTMLInputElement>("business-goal-input");
const personaSelect = getElement<HTMLSelectElement>("persona-select");
const saveSuggestionsButton = getElement<HTMLButtonElement>("save-suggestions-button");
const compareButton = getElement<HTMLButtonElement>("compare-button");
const comparisonResultEl = getElement<HTMLDivElement>("comparison-result");

// Tracks which persona was used for the most recently requested heatmap, so
// the "heatmap-drawn" handler (which only receives a plain success signal
// from code.ts) can still mention it in the final status message.
let lastPersonaLabel = "";

// Holds the most recent successful CRO analysis so "Paste to Figma" can send
// it to code.ts on demand — the plugin UI has no other place to persist it
// once the backend response has been received.
let lastCROAnalysis: CROAnalysis | null = null;
let lastAnalyzedFrameName = "";
let lastBusinessGoalUsed = "";
let lastPersonaSlugUsed = "";

// The "before" snapshot for the Post-Fix Validation Report: whatever
// analysis/images were current at the moment "Apply Selected
// Recommendations" was clicked. Blob objects (not just their blob: URLs,
// which get revoked shortly after each <img> loads) are kept so a fresh
// object URL can be minted for a new <img> in the report later.
let beforeAnalysisSnapshot: CROAnalysis | null = null;
let beforeScreenshotBlob: Blob | null = null;
let beforeHeatmapBlob: Blob | null = null;

interface PendingEditPlanFlow {
  selectedRecommendations: Recommendation[];
  applyButton: HTMLButtonElement;
  unsupportedContainer: HTMLElement;
}

// Bridges the "Apply Selected Recommendations" click through the
// request-node-tree -> backend edit-plan -> apply-edit-plan round trip,
// since window.onmessage handlers are event-based rather than awaitable —
// this is where the in-flight flow's UI references live between messages.
let pendingEditPlanFlow: PendingEditPlanFlow | null = null;

interface PendingValidation {
  reportContainer: HTMLElement;
  button: HTMLButtonElement;
}

// Same bridging pattern as pendingEditPlanFlow, for the "Validate Changes" round trip.
let pendingValidation: PendingValidation | null = null;

async function loadPersonas(): Promise<void> {
  try {
    const response = await fetch(PERSONAS_ENDPOINT);
    if (!response.ok) {
      console.error(`GET ${PERSONAS_ENDPOINT} returned ${response.status} ${response.statusText}`);
      setStatus(`Could not load personas (server returned ${response.status}) — using default only.`);
      return;
    }
    const personas = (await response.json()) as PersonaOption[];
    personas
      .filter((persona) => persona.slug !== "general")
      .forEach((persona) => {
        const option = document.createElement("option");
        option.value = persona.slug;
        option.textContent = persona.label;
        option.title = persona.description;
        personaSelect.appendChild(option);
      });
  } catch (error) {
    // Backend unreachable at load time — leave just the default "General
    // visitor" option, but surface *why* instead of failing silently, since
    // this is otherwise indistinguishable from "there are just no personas".
    console.error(`Failed to load personas from ${PERSONAS_ENDPOINT}:`, error);
    setStatus(`Could not reach the backend at ${BACKEND_BASE_URL} — using default persona only.`);
  }
}

void loadPersonas();

analyzeButton.addEventListener("click", () => {
  document.querySelectorAll(".status-note, .cro-analysis").forEach((existing) => existing.remove());
  setStatus("Exporting selected frame…");
  analyzeButton.disabled = true;
  lastCROAnalysis = null;
  saveSuggestionsButton.disabled = true;
  pendingEditPlanFlow = null;
  const message: PluginMessage = { type: "analyze-frame" };
  parent.postMessage({ pluginMessage: message }, "*");
});

saveSuggestionsButton.addEventListener("click", () => {
  if (!lastCROAnalysis) {
    return;
  }
  saveSuggestionsButton.disabled = true;
  setStatus("Pasting suggestions to the canvas…");
  const message: PluginMessage = {
    type: "save-suggestions",
    analysis: lastCROAnalysis,
    frameName: lastAnalyzedFrameName,
    businessGoal: lastBusinessGoalUsed || undefined,
    personaLabel: lastPersonaLabel || undefined,
  };
  parent.postMessage({ pluginMessage: message }, "*");
});

compareButton.addEventListener("click", () => {
  compareButton.disabled = true;
  comparisonResultEl.innerHTML = "";
  setStatus("Exporting both selected frames…");
  const message: PluginMessage = { type: "compare-frames" };
  parent.postMessage({ pluginMessage: message }, "*");
});

window.onmessage = (event: MessageEvent): void => {
  const message = event.data.pluginMessage as UIMessage | undefined;
  if (!message) {
    return;
  }

  switch (message.type) {
    case "frame-exported":
      void handleFrameExported(message.image, message.width, message.height, message.frameName);
      break;
    case "no-frame-selected":
      analyzeButton.disabled = false;
      setStatus("Select a single frame in Figma, then try again.");
      break;
    case "heatmap-drawn": {
      analyzeButton.disabled = false;
      const personaSuffix = lastPersonaLabel ? ` using the "${lastPersonaLabel}" persona` : "";
      setStatus(`Heatmap overlay drawn on the frame${personaSuffix}.`);
      break;
    }
    case "suggestions-saved":
      saveSuggestionsButton.disabled = false;
      setStatus("Suggestions pasted to the canvas.");
      break;
    case "node-tree":
      void continueEditPlanFlow(message.nodes, message.frameName);
      break;
    case "edit-plan-applied": {
      const flow = pendingEditPlanFlow;
      if (flow) {
        flow.applyButton.disabled = false;
        pendingEditPlanFlow = null;
        beforeAnalysisSnapshot = lastCROAnalysis;
        if (message.variantSetsCreated > 0) {
          renderVariantCallout(flow.unsupportedContainer, message.variantSetsCreated);
        }
        renderValidateChangesButton(flow.unsupportedContainer);
      }
      setStatus(
        `Applied ${message.appliedCount} change(s) (${message.skippedCount} skipped) to "${message.newFrameName}".`
      );
      break;
    }
    case "duplicate-frame-exported":
      void continueValidationFlow(message.image, message.width, message.height, message.frameName);
      break;
    case "comparison-frames-exported":
      void continueComparisonFlow(message.frameA, message.frameB);
      break;
    case "error":
      analyzeButton.disabled = false;
      saveSuggestionsButton.disabled = lastCROAnalysis === null;
      compareButton.disabled = false;
      if (pendingEditPlanFlow) {
        pendingEditPlanFlow.applyButton.disabled = false;
        pendingEditPlanFlow = null;
      }
      if (pendingValidation) {
        pendingValidation.button.disabled = false;
        pendingValidation = null;
      }
      setStatus(`Error: ${message.message}`);
      break;
    default:
      break;
  }
};

function setStatus(text: string): void {
  statusEl.textContent = text;
}

/** Converts exported PNG bytes to a Base64 string, chunked to avoid call-stack limits on large images. */
function uint8ArrayToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    const chunk = bytes.subarray(offset, offset + chunkSize);
    binary += String.fromCharCode(...chunk);
  }
  return btoa(binary);
}

function base64ToUint8Array(base64: string): Uint8Array {
  const binaryString = atob(base64);
  const bytes = new Uint8Array(binaryString.length);
  for (let i = 0; i < binaryString.length; i += 1) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

function renderPreview(blob: Blob): void {
  previewEl.innerHTML = "";

  const stack = document.createElement("div");
  stack.className = "preview-stack";

  const url = URL.createObjectURL(blob);
  const img = document.createElement("img");
  img.className = "screenshot-img";
  img.src = url;
  img.alt = "Exported frame preview";
  img.onload = (): void => URL.revokeObjectURL(url);
  stack.appendChild(img);

  previewEl.appendChild(stack);
}

/**
 * Layers the heatmap overlay into the `.preview-stack` wrapper created by
 * renderPreview(), which shrink-wraps to the screenshot's rendered size so
 * the overlay lines up with it pixel-for-pixel, mirroring the Figma result.
 */
function renderHeatmapOverlayPreview(blob: Blob): void {
  const stack = previewEl.querySelector<HTMLDivElement>(".preview-stack");
  if (!stack) {
    return;
  }

  const url = URL.createObjectURL(blob);
  const img = document.createElement("img");
  img.className = "heatmap-overlay-img";
  img.src = url;
  img.alt = "Heatmap overlay preview";
  img.onload = (): void => URL.revokeObjectURL(url);
  stack.appendChild(img);
}

async function sendToBackend(
  base64Image: string,
  frameName: string,
  width: number,
  height: number,
  businessGoal: string,
  personaSlug: string,
  personaLabel: string
): Promise<BackendAnalyzeResponse> {
  const response = await fetch(BACKEND_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image: base64Image,
      frame_name: frameName,
      width,
      height,
      business_goal: businessGoal || undefined,
      persona: personaSlug || undefined,
      target_persona: personaSlug ? personaLabel : undefined,
    }),
  });

  if (!response.ok) {
    throw new Error(`Backend responded with status ${response.status}`);
  }

  return (await response.json()) as BackendAnalyzeResponse;
}

async function handleFrameExported(
  image: Uint8Array,
  width: number,
  height: number,
  frameName: string
): Promise<void> {
  setStatus(`Frame "${frameName}" exported (${width}×${height}). Preparing upload…`);

  const base64Image = uint8ArrayToBase64(image);
  const blob = new Blob([image] as BlobPart[], { type: "image/png" });
  renderPreview(blob);
  beforeScreenshotBlob = blob;
  beforeHeatmapBlob = null;

  const businessGoal = businessGoalInput.value.trim();
  const personaSlug = personaSelect.value;
  const personaLabel = personaSelect.selectedOptions[0]?.textContent ?? "";
  lastPersonaLabel = personaSlug ? personaLabel : "";
  lastPersonaSlugUsed = personaSlug;
  lastAnalyzedFrameName = frameName;
  lastBusinessGoalUsed = businessGoal;

  try {
    setStatus("Sending frame to backend for analysis…");
    const result = await sendToBackend(
      base64Image,
      frameName,
      width,
      height,
      businessGoal,
      personaSlug,
      personaLabel
    );

    if (result.cro_analysis) {
      renderCROAnalysis(result.cro_analysis);
      lastCROAnalysis = result.cro_analysis;
      saveSuggestionsButton.disabled = false;
    } else if (result.cro_analysis_error) {
      appendStatusNote(`CRO analysis unavailable: ${result.cro_analysis_error}`);
      lastCROAnalysis = null;
      saveSuggestionsButton.disabled = true;
    }

    if (result.heatmap_error || !result.heatmap_image) {
      analyzeButton.disabled = false;
      setStatus(`Heatmap generation failed: ${result.heatmap_error ?? "No heatmap image returned."}`);
      return;
    }

    const heatmapBytes = base64ToUint8Array(result.heatmap_image);
    const heatmapBlob = new Blob([heatmapBytes] as BlobPart[], { type: "image/png" });
    renderHeatmapOverlayPreview(heatmapBlob);
    beforeHeatmapBlob = heatmapBlob;

    const personaSuffix = personaSlug ? ` using the "${personaLabel}" persona` : "";
    setStatus(`Backend analysis complete. Drawing heatmap overlay${personaSuffix}…`);
    const message: PluginMessage = { type: "render-heatmap", image: heatmapBytes, width, height };
    parent.postMessage({ pluginMessage: message }, "*");
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown error contacting backend.";
    analyzeButton.disabled = false;
    setStatus(`Backend request failed: ${reason}`);
  }
}

function appendStatusNote(text: string): void {
  document.querySelectorAll(".status-note").forEach((existing) => existing.remove());

  const note = document.createElement("p");
  note.className = "status-note";
  note.textContent = text;
  statusEl.insertAdjacentElement("afterend", note);
}

function renderUnsupportedList(container: HTMLElement, unsupported: UnsupportedRecommendation[]): void {
  container.innerHTML = "";
  container.className = unsupported.length === 0 ? "" : "unsupported-note";
  if (unsupported.length === 0) {
    return;
  }

  const heading = document.createElement("p");
  heading.textContent = "Not auto-applied (review manually):";
  container.appendChild(heading);

  const list = document.createElement("ul");
  list.className = "unsupported-list";
  unsupported.forEach((entry) => {
    const item = document.createElement("li");
    item.textContent = `${entry.recommendation} — ${entry.reason}`;
    list.appendChild(item);
  });
  container.appendChild(list);
}

/**
 * Continues the "Apply Selected Recommendations" flow once code.ts responds
 * with the frame's node tree: asks the backend to translate the selected
 * recommendations into safe edit operations against those real nodes, then
 * (if any were produced) hands them back to code.ts to apply to a duplicate
 * frame. See backend/app/services/edit_agent.py for why some recommendations
 * end up in `unsupported` instead of an operation.
 */
async function continueEditPlanFlow(nodes: SerializedNode[], frameName: string): Promise<void> {
  const flow = pendingEditPlanFlow;
  if (!flow) {
    return;
  }

  try {
    setStatus("Generating edit plan…");
    const response = await fetch(EDIT_PLAN_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        frame_name: frameName,
        nodes: nodes.map((node) => ({
          id: node.id,
          name: node.name,
          type: node.type,
          x: node.x,
          y: node.y,
          width: node.width,
          height: node.height,
          characters: node.characters ?? null,
          font_size: node.fontSize ?? null,
          fill_color: node.fillColor ?? null,
        })),
        selected_recommendations: flow.selectedRecommendations,
        business_goal: lastBusinessGoalUsed || undefined,
        target_persona: lastPersonaLabel || undefined,
      }),
    });

    if (!response.ok) {
      throw new Error(`Backend responded with status ${response.status}`);
    }

    const plan = (await response.json()) as EditPlanResponse;
    if (plan.error) {
      throw new Error(plan.error);
    }

    renderUnsupportedList(flow.unsupportedContainer, plan.unsupported);

    if (plan.operations.length === 0) {
      setStatus("No selected recommendation could be safely auto-applied — see notes below.");
      flow.applyButton.disabled = false;
      pendingEditPlanFlow = null;
      return;
    }

    setStatus(`Applying ${plan.operations.length} change(s) to a duplicate frame…`);
    const message: PluginMessage = { type: "apply-edit-plan", operations: plan.operations };
    parent.postMessage({ pluginMessage: message }, "*");
    // pendingEditPlanFlow stays set until "edit-plan-applied" / "error" arrives.
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown error generating the edit plan.";
    setStatus(`Edit plan failed: ${reason}`);
    flow.applyButton.disabled = false;
    pendingEditPlanFlow = null;
  }
}

function renderCROAnalysis(analysis: CROAnalysis): void {
  document.querySelectorAll(".cro-analysis").forEach((existing) => existing.remove());
  pendingEditPlanFlow = null;

  const container = document.createElement("div");
  container.className = "cro-analysis";

  const summary = document.createElement("p");
  summary.className = "cro-summary";
  summary.textContent = analysis.overall_summary;
  container.appendChild(summary);

  const winningHeading = document.createElement("h2");
  winningHeading.className = "eyebrow";
  winningHeading.textContent = "Winning points";
  container.appendChild(winningHeading);
  const winningList = document.createElement("ul");
  winningList.className = "winning-list";
  analysis.winning_points.forEach((point) => {
    const item = document.createElement("li");
    item.textContent = point;
    winningList.appendChild(item);
  });
  container.appendChild(winningList);

  const frictionHeading = document.createElement("h2");
  frictionHeading.className = "eyebrow";
  frictionHeading.textContent = "Friction elements";
  container.appendChild(frictionHeading);
  const frictionList = document.createElement("ul");
  frictionList.className = "friction-list";
  analysis.friction_elements.forEach((entry) => {
    const item = document.createElement("li");
    const badge = document.createElement("span");
    badge.className = `badge badge-severity-${entry.severity}`;
    badge.textContent = entry.severity;
    const text = document.createElement("span");
    text.textContent = `${entry.element}: ${entry.issue}`;
    item.appendChild(badge);
    item.appendChild(text);
    frictionList.appendChild(item);
  });
  container.appendChild(frictionList);

  const recommendationsHeading = document.createElement("h2");
  recommendationsHeading.className = "eyebrow";
  recommendationsHeading.textContent = "Recommendations";
  container.appendChild(recommendationsHeading);

  const recommendationsList = document.createElement("ul");
  recommendationsList.className = "recommendations-list";

  const applyButton = document.createElement("button");
  applyButton.type = "button";
  applyButton.className = "action apply-recommendations-button";
  applyButton.textContent = "Apply Selected Recommendations";
  applyButton.disabled = true;

  const checkboxes: HTMLInputElement[] = [];
  const updateApplyButtonState = (): void => {
    applyButton.disabled = !checkboxes.some((checkbox) => checkbox.checked);
  };

  analysis.recommendations.forEach((entry, index) => {
    const item = document.createElement("li");
    const label = document.createElement("label");
    label.className = "recommendation-item";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.dataset.index = String(index);
    checkbox.addEventListener("change", updateApplyButtonState);
    checkboxes.push(checkbox);

    const body = document.createElement("span");
    const badge = document.createElement("span");
    badge.className = `badge badge-impact-${entry.expected_impact}`;
    badge.textContent = `${entry.expected_impact} impact`;
    const text = document.createElement("span");
    text.textContent = `${entry.recommendation} — ${entry.rationale}`;
    body.appendChild(badge);
    body.appendChild(document.createTextNode(" "));
    body.appendChild(text);

    label.appendChild(checkbox);
    label.appendChild(body);
    item.appendChild(label);
    recommendationsList.appendChild(item);
  });
  container.appendChild(recommendationsList);
  container.appendChild(applyButton);

  const unsupportedContainer = document.createElement("div");
  container.appendChild(unsupportedContainer);

  applyButton.addEventListener("click", () => {
    const selected = analysis.recommendations.filter((_, index) => checkboxes[index].checked);
    if (selected.length === 0) {
      return;
    }
    applyButton.disabled = true;
    unsupportedContainer.innerHTML = "";
    pendingEditPlanFlow = { selectedRecommendations: selected, applyButton, unsupportedContainer };
    setStatus("Reading design structure…");
    const message: PluginMessage = { type: "request-node-tree" };
    parent.postMessage({ pluginMessage: message }, "*");
  });

  previewEl.insertAdjacentElement("afterend", container);
}

/**
 * Calls out that create_copy_variants produced real Figma Component Variant
 * sets, staged below the duplicate frame — easy to miss otherwise, since
 * nothing about a plain "Applied N changes" status line says a native,
 * swappable variant set now exists on the canvas.
 */
function renderVariantCallout(afterElement: HTMLElement, variantSetsCreated: number): void {
  document.querySelectorAll(".variant-callout").forEach((existing) => existing.remove());

  const callout = document.createElement("div");
  callout.className = "variant-callout";
  const plural = variantSetsCreated === 1 ? "" : "s";
  callout.textContent =
    `🎨 Created ${variantSetsCreated} copy-variant component set${plural} — select the highlighted ` +
    "element on the duplicate frame and use Figma's right-hand panel to swap between " +
    "Benefit-driven / Loss-aversion / Social-proof.";

  afterElement.insertAdjacentElement("afterend", callout);
}

/**
 * Shows the "Validate Changes" button once code.ts confirms a duplicate
 * frame was created, appended right after the apply-flow's unsupported-list
 * container (both live in the same .cro-analysis section built by
 * renderCROAnalysis, which only gets torn down by a fresh "Analyze" click —
 * exactly when this button should also disappear).
 */
function renderValidateChangesButton(afterElement: HTMLElement): void {
  document.querySelectorAll(".validate-section").forEach((existing) => existing.remove());

  const section = document.createElement("div");
  section.className = "validate-section";

  const button = document.createElement("button");
  button.type = "button";
  button.className = "action validate-changes-button";
  button.textContent = "Validate Changes";

  const reportContainer = document.createElement("div");
  reportContainer.className = "validation-report";

  section.appendChild(button);
  section.appendChild(reportContainer);
  afterElement.insertAdjacentElement("afterend", section);

  button.addEventListener("click", () => {
    button.disabled = true;
    reportContainer.innerHTML = "";
    pendingValidation = { reportContainer, button };
    setStatus("Re-analyzing applied changes…");
    const message: PluginMessage = { type: "validate-changes" };
    parent.postMessage({ pluginMessage: message }, "*");
  });
}

/**
 * Continues "Validate Changes" once code.ts responds with the applied-
 * changes frame's export: runs it through the same /api/analyze pipeline
 * used for the original "before" analysis (with the same business goal/
 * persona, for an apples-to-apples comparison), then renders a before/after
 * report. Also re-draws the heatmap overlay on the duplicate frame itself,
 * matching what a normal analysis run would do.
 */
async function continueValidationFlow(
  image: Uint8Array,
  width: number,
  height: number,
  frameName: string
): Promise<void> {
  const pending = pendingValidation;
  if (!pending) {
    return;
  }

  try {
    setStatus("Sending applied-changes frame to backend for analysis…");
    const base64Image = uint8ArrayToBase64(image);
    const afterScreenshotBlob = new Blob([image] as BlobPart[], { type: "image/png" });

    const result = await sendToBackend(
      base64Image,
      frameName,
      width,
      height,
      lastBusinessGoalUsed,
      lastPersonaSlugUsed,
      lastPersonaLabel
    );

    const heatmapBytes = result.heatmap_image ? base64ToUint8Array(result.heatmap_image) : null;
    const afterHeatmapBlob = heatmapBytes ? new Blob([heatmapBytes] as BlobPart[], { type: "image/png" }) : null;

    renderValidationReport(
      pending.reportContainer,
      afterScreenshotBlob,
      afterHeatmapBlob,
      result.cro_analysis ?? null,
      result.cro_analysis_error
    );

    if (heatmapBytes) {
      const drawMessage: PluginMessage = { type: "render-heatmap", image: heatmapBytes, width, height };
      parent.postMessage({ pluginMessage: drawMessage }, "*");
    }

    setStatus("Validation complete — see the before/after report below.");
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown error validating changes.";
    setStatus(`Validation failed: ${reason}`);
  } finally {
    pending.button.disabled = false;
    pendingValidation = null;
  }
}

/** One side-by-side thumbnail column (screenshot + heatmap overlay, if available) for the validation report. */
function buildValidationColumn(label: string, screenshotBlob: Blob | null, heatmapBlob: Blob | null): HTMLElement {
  const column = document.createElement("div");
  column.className = "validation-column";

  const heading = document.createElement("p");
  heading.className = "validation-column-label";
  heading.textContent = label;
  column.appendChild(heading);

  if (!screenshotBlob) {
    const missing = document.createElement("p");
    missing.textContent = "No image available.";
    column.appendChild(missing);
    return column;
  }

  const stack = document.createElement("div");
  stack.className = "preview-stack";

  const screenshotUrl = URL.createObjectURL(screenshotBlob);
  const img = document.createElement("img");
  img.className = "screenshot-img";
  img.src = screenshotUrl;
  img.alt = `${label} screenshot`;
  img.onload = (): void => URL.revokeObjectURL(screenshotUrl);
  stack.appendChild(img);

  if (heatmapBlob) {
    const heatmapUrl = URL.createObjectURL(heatmapBlob);
    const overlayImg = document.createElement("img");
    overlayImg.className = "heatmap-overlay-img";
    overlayImg.src = heatmapUrl;
    overlayImg.alt = `${label} heatmap overlay`;
    overlayImg.onload = (): void => URL.revokeObjectURL(heatmapUrl);
    stack.appendChild(overlayImg);
  }

  column.appendChild(stack);
  return column;
}

/** A single "metric: before -> after (delta)" row, styled green/red depending on whether fewer is better. */
function buildStatItem(label: string, before: number, after: number): HTMLLIElement {
  const item = document.createElement("li");
  const delta = after - before;
  const deltaText = delta === 0 ? "no change" : delta > 0 ? `+${delta}` : `${delta}`;
  item.textContent = `${label}: ${before} → ${after} (${deltaText})`;
  if (delta < 0) {
    item.className = "validation-stat-improved";
  } else if (delta > 0) {
    item.className = "validation-stat-regressed";
  }
  return item;
}

function renderValidationReport(
  container: HTMLElement,
  afterScreenshotBlob: Blob,
  afterHeatmapBlob: Blob | null,
  afterAnalysis: CROAnalysis | null,
  afterAnalysisError: string | null | undefined
): void {
  container.innerHTML = "";

  const grid = document.createElement("div");
  grid.className = "validation-grid";
  grid.appendChild(buildValidationColumn("Before", beforeScreenshotBlob, beforeHeatmapBlob));
  grid.appendChild(buildValidationColumn("After", afterScreenshotBlob, afterHeatmapBlob));
  container.appendChild(grid);

  const beforeAnalysis = beforeAnalysisSnapshot;
  if (!beforeAnalysis || !afterAnalysis) {
    const note = document.createElement("p");
    note.textContent = afterAnalysisError
      ? `After-analysis unavailable: ${afterAnalysisError}`
      : "Not enough data to compare CRO analysis before/after.";
    container.appendChild(note);
    return;
  }

  const summary = document.createElement("div");
  summary.className = "validation-summary";

  const stats = document.createElement("ul");
  stats.className = "validation-stats";
  stats.appendChild(
    buildStatItem("Friction elements", beforeAnalysis.friction_elements.length, afterAnalysis.friction_elements.length)
  );
  stats.appendChild(
    buildStatItem(
      "Open recommendations",
      beforeAnalysis.recommendations.length,
      afterAnalysis.recommendations.length
    )
  );
  summary.appendChild(stats);

  const beforeSummary = document.createElement("p");
  const beforeLabel = document.createElement("strong");
  beforeLabel.textContent = "Before: ";
  beforeSummary.appendChild(beforeLabel);
  beforeSummary.appendChild(document.createTextNode(beforeAnalysis.overall_summary));
  summary.appendChild(beforeSummary);

  const afterSummary = document.createElement("p");
  const afterLabel = document.createElement("strong");
  afterLabel.textContent = "After: ";
  afterSummary.appendChild(afterLabel);
  afterSummary.appendChild(document.createTextNode(afterAnalysis.overall_summary));
  summary.appendChild(afterSummary);

  container.appendChild(summary);
}

/** A single screenshot thumbnail with a label — reuses the same column/grid styling as the validation report. */
function buildImageColumn(label: string, blob: Blob): HTMLElement {
  const column = document.createElement("div");
  column.className = "validation-column";

  const heading = document.createElement("p");
  heading.className = "validation-column-label";
  heading.textContent = label;
  column.appendChild(heading);

  const url = URL.createObjectURL(blob);
  const img = document.createElement("img");
  img.className = "screenshot-img";
  img.src = url;
  img.alt = label;
  img.onload = (): void => URL.revokeObjectURL(url);
  column.appendChild(img);

  return column;
}

function renderComparisonThumbnails(frameA: ExportedFrame, frameB: ExportedFrame): void {
  comparisonResultEl.innerHTML = "";

  const grid = document.createElement("div");
  grid.className = "validation-grid";
  grid.appendChild(buildImageColumn(`Design A — ${frameA.name}`, new Blob([frameA.image] as BlobPart[], { type: "image/png" })));
  grid.appendChild(buildImageColumn(`Design B — ${frameB.name}`, new Blob([frameB.image] as BlobPart[], { type: "image/png" })));
  comparisonResultEl.appendChild(grid);
}

function buildComparisonDetailColumn(label: string, strengths: string[], weaknesses: string[]): HTMLElement {
  const column = document.createElement("div");
  column.className = "validation-column";

  const heading = document.createElement("p");
  heading.className = "validation-column-label";
  heading.textContent = label;
  column.appendChild(heading);

  const strengthsHeading = document.createElement("h2");
  strengthsHeading.className = "column-subheading";
  strengthsHeading.textContent = "Strengths";
  column.appendChild(strengthsHeading);
  const strengthsList = document.createElement("ul");
  strengthsList.className = "column-list";
  strengths.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    strengthsList.appendChild(li);
  });
  column.appendChild(strengthsList);

  const weaknessesHeading = document.createElement("h2");
  weaknessesHeading.className = "column-subheading";
  weaknessesHeading.textContent = "Weaknesses";
  column.appendChild(weaknessesHeading);
  const weaknessesList = document.createElement("ul");
  weaknessesList.className = "column-list";
  weaknesses.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    weaknessesList.appendChild(li);
  });
  column.appendChild(weaknessesList);

  return column;
}

function renderComparisonReport(result: ComparisonResponse, frameAName: string, frameBName: string): void {
  const banner = document.createElement("div");
  banner.className = "comparison-winner-banner";

  const winnerLabel =
    result.winner === "A"
      ? `Design A (${frameAName}) wins`
      : result.winner === "B"
        ? `Design B (${frameBName}) wins`
        : "It's a tie";
  const confidenceSuffix = result.confidence ? ` — ${result.confidence} confidence` : "";
  banner.textContent = `${winnerLabel}${confidenceSuffix}`;
  comparisonResultEl.appendChild(banner);

  if (result.reasoning) {
    const reasoning = document.createElement("p");
    reasoning.textContent = result.reasoning;
    comparisonResultEl.appendChild(reasoning);
  }

  const detailGrid = document.createElement("div");
  detailGrid.className = "validation-grid";
  detailGrid.appendChild(
    buildComparisonDetailColumn("Design A", result.frame_a_strengths, result.frame_a_weaknesses)
  );
  detailGrid.appendChild(
    buildComparisonDetailColumn("Design B", result.frame_b_strengths, result.frame_b_weaknesses)
  );
  comparisonResultEl.appendChild(detailGrid);
}

/**
 * Continues the A/B comparison flow once code.ts responds with both
 * exported frames: shows immediate thumbnails, sends both images to the
 * backend's /api/compare, then renders the winner/reasoning/strengths-
 * weaknesses report. Uses the same business goal/persona context as the
 * single-frame analysis flow.
 */
async function continueComparisonFlow(frameA: ExportedFrame, frameB: ExportedFrame): Promise<void> {
  try {
    renderComparisonThumbnails(frameA, frameB);
    setStatus("Sending both frames to backend for comparison…");

    const personaSlug = personaSelect.value;
    const personaLabel = personaSelect.selectedOptions[0]?.textContent ?? "";

    const response = await fetch(COMPARE_ENDPOINT, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        frame_a_name: frameA.name,
        frame_a_image: uint8ArrayToBase64(frameA.image),
        frame_b_name: frameB.name,
        frame_b_image: uint8ArrayToBase64(frameB.image),
        business_goal: businessGoalInput.value.trim() || undefined,
        target_persona: personaSlug ? personaLabel : undefined,
      }),
    });

    if (!response.ok) {
      throw new Error(`Backend responded with status ${response.status}`);
    }

    const result = (await response.json()) as ComparisonResponse;
    if (result.error) {
      throw new Error(result.error);
    }

    renderComparisonReport(result, frameA.name, frameB.name);
    setStatus("Comparison complete.");
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown error comparing frames.";
    setStatus(`Comparison failed: ${reason}`);
  } finally {
    compareButton.disabled = false;
  }
}
