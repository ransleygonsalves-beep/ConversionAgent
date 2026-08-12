/// <reference types="@figma/plugin-typings" />

import type { CROAnalysis, EditOperation, ExportedFrame, PluginMessage, SerializedNode, UIMessage } from "./messages";

const UI_WIDTH = 420;
const UI_HEIGHT = 640;

const HEATMAP_OVERLAY_NAME = "Attention Heatmap Overlay";

const SUGGESTIONS_FRAME_WIDTH = 480;
const SUGGESTIONS_FRAME_GAP = 80;
const SUGGESTIONS_HEADING_FONT_SIZE = 16;
const SUGGESTIONS_TITLE_FONT_SIZE = 20;
const SUGGESTIONS_BODY_FONT_SIZE = 13;

// Bounds for the node tree sent to Claude when generating an edit plan —
// keeps the payload small and predictable on very large/deep frames.
const MAX_TREE_NODES = 300;
const MAX_TREE_DEPTH = 8;
const SERIALIZABLE_NODE_TYPES = new Set(["FRAME", "COMPONENT", "INSTANCE", "GROUP", "TEXT", "RECTANGLE", "ELLIPSE"]);

const EDIT_PLAN_FRAME_GAP = 80;
const EDIT_PLAN_FRAME_SUFFIX = " (Auto-Applied Recommendations)";

// create_copy_variants stages its Figma Component Variant set below the
// duplicate frame rather than inline, matching the spec's "hidden" variants
// idea — the design team swaps between them via Figma's own right panel.
const COPY_VARIANT_PROPERTY_NAME = "Copy Variant";
const COPY_VARIANT_LABELS: Record<string, string> = {
  benefit_driven: "Benefit-driven",
  loss_aversion: "Loss-aversion",
  social_proof: "Social-proof",
};

/** A node type that can both be exported as an image and hold child nodes. */
type AnalyzableNode = FrameNode | ComponentNode;

/**
 * The most recently analyzed node's id, so "Paste to Figma" can place the
 * suggestions frame beside it even if the canvas selection has since
 * changed (or the plugin UI panel was reopened).
 */
let lastAnalyzedNodeId: string | null = null;

/**
 * The most recently created "Auto-Applied Recommendations" duplicate
 * frame's id, so "Validate Changes" can re-export and re-analyze it without
 * requiring the user to manually reselect it.
 */
let lastAppliedDuplicateNodeId: string | null = null;

figma.showUI(__html__, { width: UI_WIDTH, height: UI_HEIGHT });

figma.ui.onmessage = (message: PluginMessage): void => {
  switch (message.type) {
    case "analyze-frame":
      void handleAnalyzeFrame();
      break;
    case "render-heatmap":
      handleRenderHeatmap(message.image, message.width, message.height);
      break;
    case "save-suggestions":
      void handleSaveSuggestions(message.analysis, message.frameName, message.businessGoal, message.personaLabel);
      break;
    case "request-node-tree":
      void handleRequestNodeTree();
      break;
    case "apply-edit-plan":
      void handleApplyEditPlan(message.operations);
      break;
    case "validate-changes":
      void handleValidateChanges();
      break;
    case "compare-frames":
      void handleCompareFrames();
      break;
    default:
      break;
  }
};

/**
 * Returns the single selected frame or component, or null if the selection
 * is empty, multiple, or an unsupported node type. Analysis only makes
 * sense against exactly one exportable, child-holding node.
 */
function getSelectedTarget(): AnalyzableNode | null {
  const selection = figma.currentPage.selection;
  if (selection.length !== 1) {
    return null;
  }
  const [node] = selection;
  return node.type === "FRAME" || node.type === "COMPONENT" ? (node as AnalyzableNode) : null;
}

/**
 * Returns exactly two selected frames/components for A/B comparison, or
 * null if the selection isn't exactly two, or either isn't an analyzable
 * type. "A" and "B" follow selection array order — Figma generally
 * preserves the order nodes were added to the selection (e.g. shift-click),
 * though this isn't a documented guarantee.
 */
function getSelectedComparisonTargets(): [AnalyzableNode, AnalyzableNode] | null {
  const selection = figma.currentPage.selection;
  if (selection.length !== 2) {
    return null;
  }
  const isAnalyzable = (node: SceneNode): node is AnalyzableNode => node.type === "FRAME" || node.type === "COMPONENT";
  const [first, second] = selection;
  return isAnalyzable(first) && isAnalyzable(second) ? [first, second] : null;
}

async function handleAnalyzeFrame(): Promise<void> {
  const target = getSelectedTarget();

  if (!target) {
    const message: UIMessage = { type: "no-frame-selected" };
    figma.ui.postMessage(message);
    return;
  }

  try {
    const imageBytes: Uint8Array = await target.exportAsync({ format: "PNG" });
    lastAnalyzedNodeId = target.id;
    const message: UIMessage = {
      type: "frame-exported",
      image: imageBytes,
      width: Math.round(target.width),
      height: Math.round(target.height),
      frameName: target.name,
    };
    figma.ui.postMessage(message);
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown export error.";
    const message: UIMessage = { type: "error", message: reason };
    figma.ui.postMessage(message);
  }
}

/**
 * Removes any previously-rendered heatmap overlay from the target so
 * re-running analysis doesn't stack duplicate overlays on top of each other.
 */
function removeExistingOverlay(target: AnalyzableNode): void {
  target.children
    .filter((child) => child.name === HEATMAP_OVERLAY_NAME)
    .forEach((child) => child.remove());
}

/**
 * Composites the backend's continuous heatmap image directly on top of the
 * selected frame/component as a single full-coverage image fill, matching
 * the classic transparent -> green -> yellow -> red blended look of
 * published eye-tracking heatmaps (Figma's plugin API can place a raster
 * image as a layer fill, but can't paint a per-pixel gradient with vector
 * shapes, so the blend itself is computed backend-side and dropped in here).
 */
function handleRenderHeatmap(imageBytes: Uint8Array, width: number, height: number): void {
  const target = getSelectedTarget();

  if (!target) {
    const message: UIMessage = { type: "no-frame-selected" };
    figma.ui.postMessage(message);
    return;
  }

  try {
    removeExistingOverlay(target);

    const image = figma.createImage(imageBytes);

    const overlay: RectangleNode = figma.createRectangle();
    overlay.name = HEATMAP_OVERLAY_NAME;
    overlay.resize(width, height);
    overlay.x = 0;
    overlay.y = 0;
    overlay.locked = true;

    const fill: ImagePaint = {
      type: "IMAGE",
      imageHash: image.hash,
      scaleMode: "FILL",
    };
    overlay.fills = [fill];

    target.appendChild(overlay);
    // If target is an auto-layout frame, the layout engine repositions
    // auto-layout children into the flow (typically stacking them after
    // existing content) regardless of explicit x/y — this opts the overlay
    // out of that flow so it stays pinned at (0, 0), covering the frame
    // exactly as intended.
    setAbsolutePositioning(overlay);

    const message: UIMessage = { type: "heatmap-drawn" };
    figma.ui.postMessage(message);
    figma.notify(`Heatmap overlay generated on "${target.name}"!`);
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown error rendering the heatmap overlay.";
    const message: UIMessage = { type: "error", message: reason };
    figma.ui.postMessage(message);
  }
}

function isSceneNode(node: BaseNode): node is SceneNode {
  return "absoluteBoundingBox" in node;
}

/**
 * Places the new suggestions frame beside the most recently analyzed node
 * (by its saved absolute position), or near the current viewport center if
 * that node no longer exists (e.g. it was deleted since analysis ran).
 */
async function getSuggestionsFramePosition(): Promise<{ x: number; y: number }> {
  if (lastAnalyzedNodeId) {
    const node = await figma.getNodeByIdAsync(lastAnalyzedNodeId);
    if (node && isSceneNode(node)) {
      const box = node.absoluteBoundingBox;
      if (box) {
        return { x: box.x + box.width + SUGGESTIONS_FRAME_GAP, y: box.y };
      }
    }
  }
  const center = figma.viewport.center;
  return { x: center.x, y: center.y };
}

function formatTimestamp(): string {
  return new Date().toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function appendText(
  parent: FrameNode,
  text: string,
  fontSize: number,
  style: "Regular" | "Bold",
  muted: boolean
): TextNode {
  const node = figma.createText();
  node.fontName = { family: "Inter", style };
  node.fontSize = fontSize;
  node.characters = text;
  node.layoutAlign = "STRETCH";
  node.textAutoResize = "HEIGHT";
  if (muted) {
    node.fills = [{ type: "SOLID", color: { r: 0.45, g: 0.45, b: 0.45 } }];
  }
  parent.appendChild(node);
  return node;
}

function appendHeading(parent: FrameNode, text: string, fontSize: number): void {
  appendText(parent, text, fontSize, "Bold", false);
}

function appendBody(parent: FrameNode, text: string, muted = false): void {
  appendText(parent, text, SUGGESTIONS_BODY_FONT_SIZE, "Regular", muted);
}

/** A single checklist line, prefixed with an empty checkbox glyph the team can manually swap for ☑ or strike through when done. */
function appendChecklistItem(parent: FrameNode, text: string): void {
  appendText(parent, `☐  ${text}`, SUGGESTIONS_BODY_FONT_SIZE, "Regular", false);
}

/**
 * Builds a persisted, static "CRO Suggestions" frame on the canvas from a
 * completed analysis, so the results survive closing the plugin panel
 * (which destroys the UI iframe and everything in it). Checkboxes are a
 * plain "☐" glyph — Figma has no native interactive checkbox for
 * plugin-created content in a design file; a real clickable toggle would
 * require building a separate Figma Widget with persisted synced state.
 * Always creates a new, timestamped frame rather than overwriting a
 * previous one, so a re-run can never silently erase checkmarks a team has
 * already made by hand.
 */
async function handleSaveSuggestions(
  analysis: CROAnalysis,
  frameName: string,
  businessGoal?: string,
  personaLabel?: string
): Promise<void> {
  try {
    await figma.loadFontAsync({ family: "Inter", style: "Regular" });
    await figma.loadFontAsync({ family: "Inter", style: "Bold" });

    const position = await getSuggestionsFramePosition();

    const suggestionsFrame = figma.createFrame();
    suggestionsFrame.layoutMode = "VERTICAL";
    suggestionsFrame.primaryAxisSizingMode = "AUTO";
    suggestionsFrame.counterAxisSizingMode = "FIXED";
    suggestionsFrame.resize(SUGGESTIONS_FRAME_WIDTH, 100);
    suggestionsFrame.paddingLeft = 32;
    suggestionsFrame.paddingRight = 32;
    suggestionsFrame.paddingTop = 32;
    suggestionsFrame.paddingBottom = 32;
    suggestionsFrame.itemSpacing = 20;
    suggestionsFrame.fills = [{ type: "SOLID", color: { r: 1, g: 1, b: 1 } }];
    suggestionsFrame.x = position.x;
    suggestionsFrame.y = position.y;

    const timestamp = formatTimestamp();
    suggestionsFrame.name = `CRO Suggestions — ${frameName} — ${timestamp}`;

    appendHeading(suggestionsFrame, "CRO Suggestions", SUGGESTIONS_TITLE_FONT_SIZE);
    appendBody(suggestionsFrame, `Source frame: ${frameName}`, true);
    if (businessGoal) {
      appendBody(suggestionsFrame, `Business goal: ${businessGoal}`, true);
    }
    if (personaLabel) {
      appendBody(suggestionsFrame, `Persona: ${personaLabel}`, true);
    }
    appendBody(suggestionsFrame, `Generated ${timestamp}`, true);

    appendHeading(suggestionsFrame, "Winning Points", SUGGESTIONS_HEADING_FONT_SIZE);
    if (analysis.winning_points.length === 0) {
      appendBody(suggestionsFrame, "None identified.", true);
    }
    analysis.winning_points.forEach((point) => appendBody(suggestionsFrame, `•  ${point}`));

    appendHeading(suggestionsFrame, "Friction Elements", SUGGESTIONS_HEADING_FONT_SIZE);
    if (analysis.friction_elements.length === 0) {
      appendBody(suggestionsFrame, "None identified.", true);
    }
    analysis.friction_elements.forEach((entry) => {
      appendChecklistItem(suggestionsFrame, `[${entry.severity.toUpperCase()}] ${entry.element} — ${entry.issue}`);
    });

    appendHeading(suggestionsFrame, "Recommendations", SUGGESTIONS_HEADING_FONT_SIZE);
    if (analysis.recommendations.length === 0) {
      appendBody(suggestionsFrame, "None identified.", true);
    }
    analysis.recommendations.forEach((entry) => {
      appendChecklistItem(
        suggestionsFrame,
        `[${entry.expected_impact.toUpperCase()} IMPACT] ${entry.recommendation} — ${entry.rationale}`
      );
    });

    figma.currentPage.selection = [suggestionsFrame];
    figma.viewport.scrollAndZoomIntoView([suggestionsFrame]);

    const message: UIMessage = { type: "suggestions-saved" };
    figma.ui.postMessage(message);
    figma.notify("Suggestions pasted to the canvas.");
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown error saving suggestions.";
    const message: UIMessage = { type: "error", message: reason };
    figma.ui.postMessage(message);
  }
}

/**
 * Returns the current single-solid-fill color of a node as a "#rrggbb"
 * hex string, or undefined if the node has no fills, multiple fills, or a
 * non-solid fill (gradient/image) — those cases aren't worth describing to
 * Claude since they're outside what set_fill_color can safely rewrite.
 */
function getSolidFillHex(node: SceneNode): string | undefined {
  if (!("fills" in node)) {
    return undefined;
  }
  const fills = node.fills;
  if (!Array.isArray(fills) || fills.length !== 1) {
    return undefined;
  }
  const [fill] = fills;
  if (fill.type !== "SOLID") {
    return undefined;
  }
  const toHex = (value: number): string => Math.round(value * 255).toString(16).padStart(2, "0");
  return `#${toHex(fill.color.r)}${toHex(fill.color.g)}${toHex(fill.color.b)}`;
}

/**
 * Flattens a frame's subtree into a bounded list of {id, name, type,
 * position, size, text, fill} descriptors so the backend can ask Claude to
 * reference real, existing nodes by id rather than guessing from pixels.
 * Bounded by MAX_TREE_NODES / MAX_TREE_DEPTH so a huge or deeply nested
 * frame can't produce an unbounded payload.
 */
function serializeNodeTree(root: AnalyzableNode): SerializedNode[] {
  const results: SerializedNode[] = [];

  function visit(node: SceneNode, depth: number): void {
    if (results.length >= MAX_TREE_NODES || depth > MAX_TREE_DEPTH) {
      return;
    }

    if (SERIALIZABLE_NODE_TYPES.has(node.type)) {
      const entry: SerializedNode = {
        id: node.id,
        name: node.name,
        type: node.type,
        x: Math.round(node.x),
        y: Math.round(node.y),
        width: Math.round(node.width),
        height: Math.round(node.height),
      };

      if (node.type === "TEXT") {
        entry.characters = node.characters;
        if (typeof node.fontSize === "number") {
          entry.fontSize = node.fontSize;
        }
      }

      const fillColor = getSolidFillHex(node);
      if (fillColor) {
        entry.fillColor = fillColor;
      }

      results.push(entry);
    }

    if ("children" in node) {
      for (const child of node.children) {
        if (results.length >= MAX_TREE_NODES) {
          break;
        }
        visit(child, depth + 1);
      }
    }
  }

  visit(root, 0);
  return results;
}

/**
 * Only FRAME targets are supported for the apply-recommendations flow
 * (unlike analyze/heatmap, which also accept COMPONENT) — cloning a
 * COMPONENT node creates another top-level master component rather than an
 * instance, which is a design-system-affecting edge case out of scope for
 * this feature.
 */
async function getEditableFrame(): Promise<FrameNode | null> {
  if (!lastAnalyzedNodeId) {
    return null;
  }
  const node = await figma.getNodeByIdAsync(lastAnalyzedNodeId);
  return node && node.type === "FRAME" ? node : null;
}

async function handleRequestNodeTree(): Promise<void> {
  const frame = await getEditableFrame();
  if (!frame) {
    const message: UIMessage = {
      type: "error",
      message: "Select and analyze a single frame (not a component) before requesting an edit plan.",
    };
    figma.ui.postMessage(message);
    return;
  }

  const nodes = serializeNodeTree(frame);
  const message: UIMessage = { type: "node-tree", nodes, frameName: frame.name };
  figma.ui.postMessage(message);
}

/**
 * clone() copies a node's entire subtree in the same child order as the
 * original, into the same parent — so a lockstep depth-first walk of both
 * trees pairs up corresponding nodes 1:1, even though clone() assigns every
 * node a brand-new id. This is how operations referencing the ORIGINAL
 * frame's node ids get translated to the DUPLICATE's node ids.
 */
function buildCloneIdMapping(original: SceneNode, clone: SceneNode, mapping: Map<string, string>): void {
  mapping.set(original.id, clone.id);
  if ("children" in original && "children" in clone) {
    const originalChildren = original.children;
    const cloneChildren = clone.children;
    const count = Math.min(originalChildren.length, cloneChildren.length);
    for (let i = 0; i < count; i += 1) {
      buildCloneIdMapping(originalChildren[i], cloneChildren[i], mapping);
    }
  }
}

async function applyTextUpdate(node: TextNode, newText: string): Promise<boolean> {
  if (node.fontName === figma.mixed) {
    return false;
  }
  await figma.loadFontAsync(node.fontName);
  node.characters = newText;
  return true;
}

async function applyFontSize(node: TextNode, fontSize: number): Promise<boolean> {
  if (node.fontName === figma.mixed || fontSize <= 0) {
    return false;
  }
  await figma.loadFontAsync(node.fontName);
  node.fontSize = fontSize;
  return true;
}

function hexToRgb(hex: string): RGB | null {
  const match = /^#?([0-9a-fA-F]{6})$/.exec(hex.trim());
  if (!match) {
    return null;
  }
  const value = match[1];
  return {
    r: parseInt(value.slice(0, 2), 16) / 255,
    g: parseInt(value.slice(2, 4), 16) / 255,
    b: parseInt(value.slice(4, 6), 16) / 255,
  };
}

function applyFillColor(node: SceneNode, hex: string): boolean {
  if (!("fills" in node)) {
    return false;
  }
  const rgb = hexToRgb(hex);
  if (!rgb) {
    return false;
  }
  const existingFills = node.fills;
  if (!Array.isArray(existingFills) || existingFills.length === 0) {
    node.fills = [{ type: "SOLID", color: rgb }];
    return true;
  }
  const [firstFill] = existingFills;
  if (firstFill.type !== "SOLID") {
    return false;
  }
  node.fills = [{ ...firstFill, color: rgb }, ...existingFills.slice(1)];
  return true;
}

function applyResize(node: SceneNode, width: number, height: number): boolean {
  if (width <= 0 || height <= 0 || !("resize" in node)) {
    return false;
  }
  node.resize(width, height);
  return true;
}

/**
 * Sets internal padding on an auto-layout container — a no-op on any node
 * without auto-layout enabled, since plain frames have no padding concept
 * the layout engine will honor. Only the sides included in the operation are
 * changed.
 */
function applyPadding(node: SceneNode, operation: EditOperation): boolean {
  if (!("layoutMode" in node) || node.layoutMode === "NONE") {
    return false;
  }
  const { padding_top, padding_right, padding_bottom, padding_left } = operation;
  if (
    padding_top == null &&
    padding_right == null &&
    padding_bottom == null &&
    padding_left == null
  ) {
    return false;
  }
  if (typeof padding_top === "number") {
    node.paddingTop = padding_top;
  }
  if (typeof padding_right === "number") {
    node.paddingRight = padding_right;
  }
  if (typeof padding_bottom === "number") {
    node.paddingBottom = padding_bottom;
  }
  if (typeof padding_left === "number") {
    node.paddingLeft = padding_left;
  }
  return true;
}

/**
 * Tracks id translation across the whole apply-plan run: idMapping is the
 * original-frame -> duplicate-frame translation built once up front;
 * refMapping/refDescendantMappings grow as duplicate_node/add_text_node
 * operations run, so later operations can resolve the new_node_ref (and
 * "ref::original_descendant_id") references those operations declare.
 */
interface EditPlanContext {
  idMapping: Map<string, string>;
  refMapping: Map<string, string>;
  refDescendantMappings: Map<string, Map<string, string>>;
  /** The top-level duplicate frame itself, so operations can stage new content clear of it. */
  duplicateFrame: FrameNode;
  /** Next unused y (in duplicateFrame.parent's coordinate space) for a staged Component Variant set. */
  variantStagingY: number;
}

/**
 * Resolves an operation's node_id, which may be a real id from the
 * originally-analyzed frame, a bare new_node_ref declared by an earlier
 * duplicate_node/add_text_node operation, or "ref::original_id" for a
 * descendant of a duplicated subtree. The three-hop compound-ref lookup
 * (original id -> duplicate-frame id -> cloned-subtree id) mirrors how
 * buildCloneIdMapping is keyed at each stage.
 */
async function resolveNodeId(rawId: string, context: EditPlanContext): Promise<BaseNode | null> {
  if (rawId.includes("::")) {
    const [ref, originalDescendantId] = rawId.split("::", 2);
    const duplicateFrameId = context.idMapping.get(originalDescendantId);
    const subMapping = context.refDescendantMappings.get(ref);
    const finalId = duplicateFrameId ? subMapping?.get(duplicateFrameId) : undefined;
    return finalId ? figma.getNodeByIdAsync(finalId) : null;
  }

  const refNodeId = context.refMapping.get(rawId);
  if (refNodeId) {
    return figma.getNodeByIdAsync(refNodeId);
  }

  const duplicateFrameId = context.idMapping.get(rawId);
  return duplicateFrameId ? figma.getNodeByIdAsync(duplicateFrameId) : null;
}

/** Positions a new/duplicated node relative to an existing reference node — no absolute coordinate guessing. */
function placeNodeNear(newNode: SceneNode, referenceNode: SceneNode, position: string | null | undefined, gap: number): void {
  switch (position) {
    case "above":
      newNode.x = referenceNode.x;
      newNode.y = referenceNode.y - newNode.height - gap;
      break;
    case "left_of":
      newNode.x = referenceNode.x - newNode.width - gap;
      newNode.y = referenceNode.y;
      break;
    case "right_of":
      newNode.x = referenceNode.x + referenceNode.width + gap;
      newNode.y = referenceNode.y;
      break;
    case "below":
    default:
      newNode.x = referenceNode.x;
      newNode.y = referenceNode.y + referenceNode.height + gap;
      break;
  }
}

/**
 * Inserts a new node immediately after a reference node in their shared
 * parent's child order (mainly relevant for layer/z-order — visual position
 * is handled separately by placeNodeNear() + setAbsolutePositioning()).
 */
function insertNodeNextTo(newNode: SceneNode, referenceNode: SceneNode): void {
  // referenceNode.parent's type already guarantees ChildrenMixin (appendChild/
  // insertChild/children) whenever it's non-null, so the only real branch is
  // the null check.
  const parent = referenceNode.parent;
  if (!parent) {
    return;
  }
  const index = parent.children.indexOf(referenceNode);
  parent.insertChild(index + 1, newNode);
}

/**
 * Opts a node out of its parent's auto-layout flow so placeNodeNear()'s
 * explicit x/y actually takes effect, rather than the layout engine
 * repositioning it into the stacking order (typically at the end/bottom) —
 * a no-op when the parent has no auto-layout enabled.
 */
function setAbsolutePositioning(node: SceneNode): void {
  if ("layoutPositioning" in node) {
    node.layoutPositioning = "ABSOLUTE";
  }
}

/**
 * Clones an existing node (inheriting its real styling/fonts/effects) as a
 * new sibling, optionally relabeling/recoloring the clone immediately if
 * the clone itself is a TEXT node — relabeling a nested child (e.g. a label
 * inside a cloned button) is a separate update_text operation targeting
 * "new_node_ref::original_child_id".
 */
async function applyDuplicateNode(operation: EditOperation, context: EditPlanContext): Promise<boolean> {
  if (!operation.new_node_ref) {
    return false;
  }
  const source = await resolveNodeId(operation.node_id, context);
  if (!source || !isSceneNode(source)) {
    return false;
  }

  const clone = source.clone();
  insertNodeNextTo(clone, source);
  setAbsolutePositioning(clone);
  placeNodeNear(clone, source, operation.position, operation.gap ?? 0);

  const subMapping = new Map<string, string>();
  buildCloneIdMapping(source, clone, subMapping);
  context.refMapping.set(operation.new_node_ref, clone.id);
  context.refDescendantMappings.set(operation.new_node_ref, subMapping);

  if (clone.type === "TEXT") {
    if (typeof operation.new_text === "string") {
      await applyTextUpdate(clone, operation.new_text);
    }
    if (typeof operation.color === "string") {
      applyFillColor(clone, operation.color);
    }
  } else if (typeof operation.color === "string") {
    applyFillColor(clone, operation.color);
  }

  return true;
}

/**
 * Creates a brand-new standalone TEXT node near an existing anchor node —
 * used when no similar existing element exists to duplicate instead.
 */
async function applyAddTextNode(operation: EditOperation, context: EditPlanContext): Promise<boolean> {
  if (!operation.new_node_ref || typeof operation.new_text !== "string") {
    return false;
  }
  const anchor = await resolveNodeId(operation.node_id, context);
  if (!anchor || !isSceneNode(anchor)) {
    return false;
  }

  await figma.loadFontAsync({ family: "Inter", style: "Regular" });

  const newText = figma.createText();
  newText.fontName = { family: "Inter", style: "Regular" };
  newText.fontSize = typeof operation.font_size === "number" && operation.font_size > 0 ? operation.font_size : 13;
  newText.characters = operation.new_text;

  if (typeof operation.color === "string") {
    applyFillColor(newText, operation.color);
  }

  insertNodeNextTo(newText, anchor);
  setAbsolutePositioning(newText);
  placeNodeNear(newText, anchor, operation.position, operation.gap ?? 0);

  context.refMapping.set(operation.new_node_ref, newText.id);
  context.refDescendantMappings.set(operation.new_node_ref, new Map());

  return true;
}

/**
 * Resolves an operation's `text_node_id` (an id from the ORIGINAL analyzed
 * frame) to the corresponding node inside `clone`, given `source` (the
 * duplicate-frame-space node `clone` was cloned from). Mirrors the two-hop
 * translation resolveNodeId() does for "ref::original_id": original id ->
 * duplicate-frame id (via context.idMapping) -> clone id (via a fresh
 * source->clone mapping, since each variant clone needs its own).
 */
async function resolveClonedTextTarget(
  clone: SceneNode,
  source: SceneNode,
  textNodeId: string | null | undefined,
  context: EditPlanContext
): Promise<TextNode | null> {
  if (!textNodeId) {
    return clone.type === "TEXT" ? clone : null;
  }
  const duplicateFrameId = context.idMapping.get(textNodeId);
  if (!duplicateFrameId) {
    return null;
  }
  const subMapping = new Map<string, string>();
  buildCloneIdMapping(source, clone, subMapping);
  const clonedId = subMapping.get(duplicateFrameId);
  if (!clonedId) {
    return null;
  }
  const node = await figma.getNodeByIdAsync(clonedId);
  return node && node.type === "TEXT" ? node : null;
}

/**
 * Turns a create_copy_variants operation into a real, toggleable Figma
 * Component Variant set: clones `node_id` once per variant, rewrites its
 * copy, converts each clone into a COMPONENT named "Copy Variant=<Label>"
 * (Figma infers the variant property from that naming convention), combines
 * them into a COMPONENT_SET staged well clear of the duplicate frame, and
 * drops a swappable instance of the first variant into the original slot.
 */
async function applyCreateCopyVariants(operation: EditOperation, context: EditPlanContext): Promise<boolean> {
  const variants = operation.variants;
  if (!variants || variants.length !== 3) {
    return false;
  }
  const source = await resolveNodeId(operation.node_id, context);
  if (!source || !isSceneNode(source)) {
    return false;
  }
  const sourceParent = source.parent;
  if (!sourceParent || !("appendChild" in sourceParent)) {
    return false;
  }
  const stagingParent = context.duplicateFrame.parent;
  if (!stagingParent || !("appendChild" in stagingParent)) {
    return false;
  }

  const cleanupOnFailure: SceneNode[] = [];
  try {
    const components: ComponentNode[] = [];
    for (const variant of variants) {
      const clone = source.clone();
      insertNodeNextTo(clone, source);
      cleanupOnFailure.push(clone);

      const textTarget = await resolveClonedTextTarget(clone, source, operation.text_node_id, context);
      if (!textTarget) {
        // Thrown (not returned) so the catch block below still runs its
        // cleanup pass over every clone pushed to cleanupOnFailure so far.
        throw new Error("Could not resolve the text node for this copy variant.");
      }
      await applyTextUpdate(textTarget, variant.text);

      clone.name = `${COPY_VARIANT_PROPERTY_NAME}=${COPY_VARIANT_LABELS[variant.framework] ?? variant.framework}`;
      components.push(figma.createComponentFromNode(clone));
    }

    const componentSet = figma.combineAsVariants(components, stagingParent);
    cleanupOnFailure.push(componentSet);
    componentSet.x = context.duplicateFrame.x;
    componentSet.y = context.variantStagingY;
    context.variantStagingY = componentSet.y + componentSet.height + EDIT_PLAN_FRAME_GAP;

    await figma.loadFontAsync({ family: "Inter", style: "Regular" });
    const label = figma.createText();
    label.fontName = { family: "Inter", style: "Regular" };
    label.fontSize = 13;
    label.characters =
      "Copy Variants — select the highlighted element on the frame above and use Figma's right panel to swap between Benefit-driven / Loss-aversion / Social-proof.";
    label.x = componentSet.x;
    label.y = componentSet.y - label.height - 8;
    insertNodeNextTo(label, componentSet);
    cleanupOnFailure.push(label);

    const defaultComponent = components[0];
    const instance = defaultComponent.createInstance();
    insertNodeNextTo(instance, source);
    cleanupOnFailure.push(instance);
    instance.x = source.x;
    instance.y = source.y;
    setAbsolutePositioning(instance);

    source.remove();
    return true;
  } catch {
    for (const node of cleanupOnFailure) {
      if (!node.removed) {
        node.remove();
      }
    }
    return false;
  }
}

async function applyOperation(operation: EditOperation, context: EditPlanContext): Promise<boolean> {
  try {
    if (operation.operation === "duplicate_node") {
      return await applyDuplicateNode(operation, context);
    }
    if (operation.operation === "add_text_node") {
      return await applyAddTextNode(operation, context);
    }
    if (operation.operation === "create_copy_variants") {
      return await applyCreateCopyVariants(operation, context);
    }

    const node = await resolveNodeId(operation.node_id, context);
    if (!node) {
      return false;
    }

    switch (operation.operation) {
      case "update_text":
        return node.type === "TEXT" && typeof operation.new_text === "string"
          ? await applyTextUpdate(node, operation.new_text)
          : false;
      case "set_font_size":
        return node.type === "TEXT" && typeof operation.font_size === "number"
          ? await applyFontSize(node, operation.font_size)
          : false;
      case "set_fill_color":
        return isSceneNode(node) && typeof operation.color === "string"
          ? applyFillColor(node, operation.color)
          : false;
      case "resize":
        return isSceneNode(node) && typeof operation.width === "number" && typeof operation.height === "number"
          ? applyResize(node, operation.width, operation.height)
          : false;
      case "set_padding":
        return isSceneNode(node) ? applyPadding(node, operation) : false;
      default:
        return false;
    }
  } catch {
    return false;
  }
}

/**
 * Applies a backend-generated edit plan to a DUPLICATE of the analyzed
 * frame — never the original — so a misidentified node or a bad-looking
 * edit never destructively overwrites the user's actual design. The
 * duplicate is placed directly below the original and named distinctly.
 * Operations run strictly in array order, since a duplicate_node/
 * add_text_node operation must execute before any later operation that
 * references the new_node_ref it declares.
 */
async function handleApplyEditPlan(operations: EditOperation[]): Promise<void> {
  try {
    const target = await getEditableFrame();
    if (!target) {
      const message: UIMessage = {
        type: "error",
        message: "Select and analyze a single frame (not a component) before applying recommendations.",
      };
      figma.ui.postMessage(message);
      return;
    }

    const duplicate = target.clone();
    duplicate.name = `${target.name}${EDIT_PLAN_FRAME_SUFFIX}`;
    // Same parent as the original (clone() preserves it), so plain
    // parent-relative x/y — not absoluteBoundingBox — is the correct frame
    // of reference here.
    duplicate.x = target.x;
    duplicate.y = target.y + target.height + EDIT_PLAN_FRAME_GAP;

    const context: EditPlanContext = {
      idMapping: new Map<string, string>(),
      refMapping: new Map<string, string>(),
      refDescendantMappings: new Map<string, Map<string, string>>(),
      duplicateFrame: duplicate,
      variantStagingY: duplicate.y + duplicate.height + EDIT_PLAN_FRAME_GAP,
    };
    buildCloneIdMapping(target, duplicate, context.idMapping);

    let appliedCount = 0;
    let skippedCount = 0;
    let variantSetsCreated = 0;

    for (const operation of operations) {
      if (await applyOperation(operation, context)) {
        appliedCount += 1;
        if (operation.operation === "create_copy_variants") {
          variantSetsCreated += 1;
        }
      } else {
        skippedCount += 1;
      }
    }

    figma.currentPage.selection = [duplicate];
    figma.viewport.scrollAndZoomIntoView([duplicate]);
    lastAppliedDuplicateNodeId = duplicate.id;

    const message: UIMessage = {
      type: "edit-plan-applied",
      appliedCount,
      skippedCount,
      newFrameName: duplicate.name,
      variantSetsCreated,
    };
    figma.ui.postMessage(message);
    figma.notify(`Applied ${appliedCount} change(s) to "${duplicate.name}".`);
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown error applying recommendations.";
    const message: UIMessage = { type: "error", message: reason };
    figma.ui.postMessage(message);
  }
}

/**
 * Re-exports the "Auto-Applied Recommendations" duplicate frame so the UI
 * can send it through the same /api/analyze pipeline used for the original
 * "before" analysis, producing a comparable "after" result for the
 * validation report. Re-selects the duplicate first so a subsequent
 * render-heatmap message (which targets the current selection) lands on it
 * even if the canvas selection changed since Apply ran.
 */
async function handleValidateChanges(): Promise<void> {
  if (!lastAppliedDuplicateNodeId) {
    const message: UIMessage = {
      type: "error",
      message: "No applied changes to validate yet — run Apply Selected Recommendations first.",
    };
    figma.ui.postMessage(message);
    return;
  }

  const node = await figma.getNodeByIdAsync(lastAppliedDuplicateNodeId);
  if (!node || node.type !== "FRAME") {
    const message: UIMessage = {
      type: "error",
      message: "The applied-changes frame no longer exists — it may have been deleted or renamed.",
    };
    figma.ui.postMessage(message);
    return;
  }

  figma.currentPage.selection = [node];

  try {
    const imageBytes: Uint8Array = await node.exportAsync({ format: "PNG" });
    const message: UIMessage = {
      type: "duplicate-frame-exported",
      image: imageBytes,
      width: Math.round(node.width),
      height: Math.round(node.height),
      frameName: node.name,
    };
    figma.ui.postMessage(message);
  } catch (error) {
    const reason =
      error instanceof Error ? error.message : "Unknown error exporting the applied-changes frame.";
    const message: UIMessage = { type: "error", message: reason };
    figma.ui.postMessage(message);
  }
}

async function exportFrameForComparison(node: AnalyzableNode): Promise<ExportedFrame> {
  const image: Uint8Array = await node.exportAsync({ format: "PNG" });
  return {
    image,
    width: Math.round(node.width),
    height: Math.round(node.height),
    name: node.name,
  };
}

/**
 * Exports both frames/components currently selected for A/B comparison.
 * Requires exactly two selected — the plugin has no other way to know
 * which two of potentially many frames on the canvas the user means.
 */
async function handleCompareFrames(): Promise<void> {
  const targets = getSelectedComparisonTargets();
  if (!targets) {
    const message: UIMessage = {
      type: "error",
      message: "Select exactly two frames or components on the canvas to compare.",
    };
    figma.ui.postMessage(message);
    return;
  }

  const [first, second] = targets;

  try {
    const [frameA, frameB] = await Promise.all([
      exportFrameForComparison(first),
      exportFrameForComparison(second),
    ]);

    const message: UIMessage = { type: "comparison-frames-exported", frameA, frameB };
    figma.ui.postMessage(message);
  } catch (error) {
    const reason = error instanceof Error ? error.message : "Unknown error exporting the selected frames.";
    const message: UIMessage = { type: "error", message: reason };
    figma.ui.postMessage(message);
  }
}
