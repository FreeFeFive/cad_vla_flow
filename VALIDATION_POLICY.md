# Validation Policy

The project reports two validation tracks with different meanings.

## Primary: seen-scene variation

The current STEP and source part have already appeared in the training pool.
The target is regenerated independently while changing one factor at a time:

- `support`: choose another planar BRep support face;
- `profile`: scale the Profile UV geometry by `0.90` or `1.10`;
- `operation`: switch Join and Cut.

Target generation is CAD-compiled and model-independent. The model receives
only the new current/goal observation. Report module metrics, parameter errors,
FreeCAD execution, and strict CAD success separately for each variation kind.

## Secondary: unseen-design generalization

The original design-disjoint validation split remains available as a separate
benchmark. It must not be replaced by the seen-scene score, because a high
seen-scene score does not establish generalization to a new design.

## Interpretation rules

- Compiled/executed/solid-valid means the prediction is structurally accepted;
  it is not equivalent to strict geometric success.
- The operation counterfactual keeps the other action fields fixed. Its score
  is diagnostic because operation and signed-distance semantics can be
  correlated in natural data.
- No model fitting or checkpoint selection is allowed while constructing the
  variation panel.
