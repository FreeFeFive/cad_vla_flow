# ReACT core and continuation interface

Source: Ding et al., *ReACT: Reward-informed Autoregressive Decision CAD
Transformer*, AAAI-26, local `paper2cvpr1/05319-AAAI26.DingY-CV.pdf`, printed
pages 3616–3618. The supplied PDF's main text refers to an appendix for further
settings; those settings are not contained in this PDF. This is our mechanism
implementation, not the authors' source or a claim of reproduced performance.

## Provenance of choices

| Component | Specification | Provenance |
|---|---|---|
| Point input | 4096 surface points; XYZ and normals | Main text p.3617–3618. Input count is sampled by the data pipeline, not changed silently by the model. |
| Point encoder | Modified DGCNN, k=60, per-point features | Main text p.3618, citing Wang et al. 2019. **Not PointNet++.** Dynamic feature-space neighborhoods and EdgeConv follow that cited architecture. |
| Latent width | 256 | Main text p.3618 |
| Point-command fusion | 8 masked self-attention layers, point cross-attention from layer 2 | Main text p.3618 and Eq.4 |
| Scaffold geometry | Exclusive union of prior LBPs; extrusion slab and projected loop distance | Eq.2 and p.3617. World contours are densely sampled by the codec. |
| Scaffold attention | 2 cross-attention blocks; all point features query selected scaffold features; row-wise max pooling | Eq.3 and p.3617–3618 |
| State | Linear projection of fusion feature concatenated with scaffold token | Eq.5 |
| Trajectory | Interleaved RTG, state, action; 4 causal self-attention layers | Eq.1 and p.3618 |
| Parameter prediction | 256 classes per channel; masked label-smoothed cross entropy | p.3617–3618 |
| Native pair path | `parameter_slots=2` by default, independent channel embeddings/heads, summed input embeddings | Eq.4's px/py path. The main PDF does not specify a complete px/py-to-CAD token dictionary; no such dictionary is invented here. |
| EdgeConv channels | 64,64,128,256, concatenated and projected to 256; LayerNorm | Our explicit choice. Exact modified-DGCNN channel/normalization details are absent from the supplied paper. |
| Attention heads / FFN / dropout | 8 / 4×width / 0.1 | Our explicit choices; not claimed as paper settings. |
| Label smoothing / context | 0.1 / 256 modeling steps | Our explicit choices; configurable. |
| Alignment reward | Sum of bidirectional mean `max(0,1-distance/epsilon)` | Eq.7; range 0–2. This is a positive soft-inlier score, not standard negative Chamfer. |
| LBP coverage reward | Current B_t point fraction, not accumulated scaffold fraction | Eq.6 and p.3618 |
| Time reward | Per-token penalty; END bonus only when alignment passes an explicit threshold | Paper specifies the terms but not their numerical values/completion threshold. Defaults 0.01 penalty, 1 bonus and alignment≥1.9 are our configurable choices. |
| Geometry tolerances | Alignment 0.05, sketch 0.02, slab margin 0.01 | Our configurable choices in a common normalized frame; not values attributed to the paper. |
| RTG | Undiscounted suffix sum offline; inference return decremented by observed own-prediction reward | Eq.1 and p.3617. Initial inference RTG must be fixed from training statistics/development protocol, never future GT rewards. |
| Decode | Greedy top-1 with explicit context cap | Our inference choice; context and CAD calls must be recorded. |
| Current-state branch | Encode current CAD points with the model's own DGCNN, pool and project into state | Continuation adaptation, off in default pair config and on in `ReACTConfig.continuation()`. No Ours memory/frontend. |
| 16-field CAD interface | Six DeepCAD commands and 16 independently classified parameter channels | Continuation representation adaptation, **not** the paper's original px/py tokenizer. `ReACTConfig.continuation()` selects this explicitly. |
| Optional language hint | 31-entry embedding, 0-pad masked mean, max 24 tokens, added to state | Continuation adaptation to match Ours' existing task observation; uses only the same provided observation IDs. No extra GT-derived hints. Absent/all-pad gives zero. |
| Signed extrusion | min/max slab bounds for signed height | Continuation adaptation of Eq.2's positive-height convention |
| Scaffold update timing | Codec feedback when a predicted loop/extrusion becomes geometrically defined | DeepCAD EXT-last adapter; do not use a future GT EXT to create an earlier scaffold. |

The native pair model and the 16-field adapter share core mechanisms, but the
adapter is named `ReACT-adapt`. The six-command dictionary itself comes from the
shared DeepCAD codec; it is not established by the ReACT main paper's Eq.4.

## Tensor interface

```python
config = ReACTConfig.continuation()  # paper widths/layers, 16-field adapter
model = ReACTModel(config)
output = model(
    current_points,     # float [B,Ncurrent,6], XYZ+normal in common frame
    goal_points,        # float [B,Ngoal,6], fixed goal population for scaffold
    commands,           # long [B,T], 0..5; no -1 padding IDs
    parameters,         # long [B,T,16], 0..255; -1 for unused fields
    returns_to_go,      # float [B,T], offline suffix reward sum
    scaffold_masks,     # bool [B,T,Ngoal], only actions strictly before t
    padding_mask,       # optional bool [B,T], True means padded
    task_tokens=ids,    # optional long [B,<=24], same existing task hint
)
losses = model.loss(output, commands, parameters, parameter_mask, padding_mask)
```

Outputs: `command_logits[B,T,6]`, `parameter_logits[B,T,16,256]`, and
`condition_embedding[B,T,256]`. `state_embedding` and `scaffold_embedding` are
also returned for mechanism inspection. Command IDs: Line=0, Arc=1, Circle=2,
EOS=3, SOL=4, EXT=5. Slots:
`x,y,alpha,flag,r,theta,phi,gamma,px,py,pz,size,e1,e2,boolean,extent`.
Unused parameter masks come from the shared codec, not labels at inference.
XYZ-only input requires an explicit `point_channels=3` adaptation; normals are
never silently fabricated.

The state at t uses right-shifted command-fusion inputs and only prior actions;
the supervised action token a_t is after state_t in the causal trajectory.
RTG intentionally contains future **offline rewards as a desired-return
condition**; future action labels never enter the prediction of a_t.

## Free generation and geometry feedback

```python
model.eval()
result = model.generate(                 # .sample is an alias
    current_points, goal_points,
    initial_return=desired_return,       # float [B], predetermined protocol
    initial_scaffold=initial_mask,       # optional bool [B,Ngoal]
    max_new_tokens=64,
    stop_command_ids=(3,),               # EOS: native edit may need many EXT
    parameter_mask_by_command=argmask,   # optional bool [6,16] from codec
    task_tokens=ids,
    feedback_fn=predicted_geometry_feedback,
)
```

`feedback_fn(commands[B,L], parameters[B,L,16])` receives the complete supplied
prefix plus generated history, with the just-predicted token included. Return
`{"reward": float[B], "lbp_mask": bool[B,Ngoal]}` on the same device. For
non-closure tokens, return zero LBP and the configured per-token time reward.
On a predicted EXT, decode **predicted** loop contours, plane and
extrusion through the codec, execute the newly completed EXT, and compute its
LBPs. At native-edit EOS, evaluate the actual predicted result against the fixed
task target to compute Eq.7. Infeasible
CAD must be handled explicitly by the caller; it must not be replaced by GT.
The model unions LBPs and subtracts observed reward from remaining RTG.
Every geometry/CAD call and sampling cost belongs in the inference budget.
Feedback must use the exact same goal-point population/order as the masks.

For a nonempty supplied prefix, pass all of
`history_commands[B,H]`, `history_parameters[B,H,S]`,
`history_returns[B,H]`, `history_scaffolds[B,H,Ngoal]`.
`initial_scaffold`/`initial_return` are the state **after** that prefix.
The total prefix plus generation budget must fit `max_sequence`.

Returns only new `commands[B,Lnew]`, `parameters[B,Lnew,S]`, `lengths[B]`,
last active `condition_embedding[B,width]`, accumulated `scaffold_mask`,
`remaining_return`, and decode metadata. Rows after a member stops contain EOS
(or the first configured stop command) and -1 parameters; use `lengths`.
Callbacks see the full padded batched history, so they must ignore everything
after a member's first stop token. There is no teacher action argument.

Omitting feedback is allowed only with explicit
`diagnostic_static_scaffold=True`, which is recorded in metadata. This mode
checks decoder mechanics and cannot be reported as full dynamic ReACT inference.

## Validation scope

`tests/test_external_react.py` covers offline RTG, Eq.2 slab/contour selection,
exclusive scaffold union, current-loop reward, causal no-label leakage,
RTG/scaffold/task condition effects, both 2/16-channel paths, CPU backward and
free callback decoding. These checks establish executable mechanisms, not a
trained reconstruction score or an end-to-end CAD interface round trip.
The shared codec has independent world-coordinate roundtrip/capacity tests.
`tests/test_external_react_feedback.py` additionally checks real-history frame
conversion, exclusive masks, EOS-only alignment, horizon-only terminal bonus,
history supervision masks, capacity failures, incremental multiple-EXT
execution, sticky failures and measurement-target isolation. A real-CAD callback
smoke has executed a GT quantized native edit, reloaded the produced STEP and
sampled its own surface before computing EOS reward. That integration smoke is
not an evaluation of trained predictions.

## Recorded demonstration feedback adapter

`tools/prepare_external_react_feedback.py` accepts a **full** compact native
dataset. A small output subset still resolves each anchor's complete preceding
and subsequent native edits from that full source. It excludes every trajectory
containing a filtered/unrepresentable native edit, records the reasons, and never
silently truncates history to fit context. These training exclusions do not
remove any closed-loop evaluation instance from its planned denominator.

For each anchor, preceding actions are encoded again in its normalization
frame. All historical and current LBPs are computed on that anchor's own fixed
goal-point population. Historical EOS boundaries are preserved. Model attention
can see the complete preceding prefix, but `loss_padding_mask` masks historical
positions from current-edit supervision. `padding_mask` only masks actual
padding. Future commands/schemas/point clouds are not model inputs; offline
future rewards enter solely through desired RTG.

All tokens receive the configured time penalty; each EXT adds only its own
profile's LBP fraction and updates the scaffold; native-edit EOS receives Eq.7
alignment using its recorded **native immediate-next** surface. Only the final
planned edit's EOS can receive the conditional terminal bonus. This reward
schedule is a task adaptation: native multi-profile edits have no recorded
per-profile intermediate result, so such results are not invented or replaced
with the final edit state. Offline reward geometry is the original native
demonstration, not a claimed kernel replay of its quantized labels. Every source
surface and reward/codec implementation is SHA256-receipted in the audit.

`collate_react_rows(rows, device=None)` returns complete-prefix `commands`,
`parameters`, `parameter_mask`, `padding_mask`, `loss_padding_mask`,
`react_returns_to_go`, `react_scaffold_masks`, and the original current/goal
points and fixed task-token hint. Original GT geometry stays in metadata outside
the model call. Desired initial return is fixed before evaluation as the 90th
percentile of training anchors' initial current-edit RTG; the exact value is
stored in `audit.json` and dataset spec. Validation rows overlap training and
provide only a training-domain diagnostic.

`NativeReACTFeedback(executor, current_step, goal_points, center, scale,
work_dir, terminal_edit=False, measurement_target_step=None,
history_length=0)` implements the same reward timing online. It executes only
each newly completed predicted EXT on the previous predicted STEP. Every EXT
failure is sticky. `last_execution` aggregates execution/solid validity over the
complete edit, while its output STEP is the accumulated actual result.
`measurement_target_step` is passed only to the executor's endpoint measurement;
it never affects rewards, scaffold, selection or next-state observations.

At EOS it uses `FreeCADSurfaceRenderer` on the actual generated STEP, with area
surface sampling and a deterministic subset, normalized in the task frame. It
does not use the executor's convenience tessellation/bounding-box point output
as a reward cloud. Inference history, observed desired RTG and accumulated
scaffold must persist across native edits; the runner checks that goal point
indices and normalization frame stay fixed across the trajectory before reusing
masks. `history_length` prevents an inference callback from re-executing earlier
edit boundaries.
