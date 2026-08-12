/**
 * Shared message contract between the plugin sandbox (code.ts) and the UI
 * iframe (ui.ts). Keeping both sides typed against the same union prevents
 * drift between what one side sends and the other expects.
 */

export interface Recommendation {
  recommendation: string;
  rationale: string;
  expected_impact: string;
}

export interface CROAnalysis {
  winning_points: string[];
  friction_elements: Array<{ element: string; issue: string; severity: string }>;
  recommendations: Recommendation[];
  overall_summary: string;
}

/** A flattened description of one Figma node, sent to the backend so Claude can reference real elements by id. */
export interface SerializedNode {
  id: string;
  name: string;
  type: string;
  x: number;
  y: number;
  width: number;
  height: number;
  characters?: string;
  fontSize?: number;
  fillColor?: string;
}

/** One variant produced by a create_copy_variants operation. */
export interface CopyVariant {
  framework: "benefit_driven" | "loss_aversion" | "social_proof";
  text: string;
}

/**
 * One edit in a plan, applied to a DUPLICATE of the analyzed frame (see
 * backend/app/services/edit_agent.py for the full rationale). Fields are
 * nullable rather than a discriminated union to match the flat JSON schema
 * both Claude backends validate against.
 *
 * Five operations edit an EXISTING node (referenced by real node_id):
 * update_text, set_fill_color, resize, set_font_size, set_padding.
 * Two create a NEW node — duplicate_node (clone an existing node, inheriting
 * its real styling) and add_text_node (a standalone new text node) — each
 * declaring a `new_node_ref` that later operations may target, either
 * directly or as "new_node_ref::original_descendant_id" for a node inside a
 * duplicated subtree. Operations must be applied in array order since a ref
 * has to be declared before it's used.
 *
 * create_copy_variants produces exactly 3 psychological-framework-labeled
 * copy variants for `node_id` (or its `text_node_id` descendant); the caller
 * turns these into a real Figma Component Variant set (see
 * applyCreateCopyVariants in code.ts) rather than picking one on the
 * backend's behalf. fix_contrast is resolved server-side into an ordinary
 * set_fill_color before a plan ever reaches this side, so it never appears
 * here.
 */
export interface EditOperation {
  operation:
    | "update_text"
    | "set_fill_color"
    | "resize"
    | "set_font_size"
    | "set_padding"
    | "duplicate_node"
    | "add_text_node"
    | "create_copy_variants";
  node_id: string;
  new_text?: string | null;
  color?: string | null;
  width?: number | null;
  height?: number | null;
  font_size?: number | null;
  new_node_ref?: string | null;
  position?: "below" | "above" | "left_of" | "right_of" | null;
  gap?: number | null;
  padding_top?: number | null;
  padding_right?: number | null;
  padding_bottom?: number | null;
  padding_left?: number | null;
  text_node_id?: string | null;
  variants?: CopyVariant[] | null;
}

/** One side's exported image + metadata for an A/B comparison. */
export interface ExportedFrame {
  image: Uint8Array;
  width: number;
  height: number;
  name: string;
}

export type PluginMessage =
  | { type: "analyze-frame" }
  | { type: "render-heatmap"; image: Uint8Array; width: number; height: number }
  | {
      type: "save-suggestions";
      analysis: CROAnalysis;
      frameName: string;
      businessGoal?: string;
      personaLabel?: string;
    }
  | { type: "request-node-tree" }
  | { type: "apply-edit-plan"; operations: EditOperation[] }
  | { type: "validate-changes" }
  | { type: "compare-frames" };

export type UIMessage =
  | { type: "frame-exported"; image: Uint8Array; width: number; height: number; frameName: string }
  | { type: "no-frame-selected" }
  | { type: "heatmap-drawn" }
  | { type: "suggestions-saved" }
  | { type: "node-tree"; nodes: SerializedNode[]; frameName: string }
  | {
      type: "edit-plan-applied";
      appliedCount: number;
      skippedCount: number;
      newFrameName: string;
      variantSetsCreated: number;
    }
  | { type: "duplicate-frame-exported"; image: Uint8Array; width: number; height: number; frameName: string }
  | { type: "comparison-frames-exported"; frameA: ExportedFrame; frameB: ExportedFrame }
  | { type: "error"; message: string };
