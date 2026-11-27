# TransCAD independent paper-based reproduction

This implementation follows **TransCAD: A Hierarchical Transformer for CAD
Sequence Inference from Point Clouds**, ECCV 2024, arXiv:2407.12702v2.
It is a new implementation from the paper, not released author model code or
pretrained weights. The official repository
[cvi2snt/transcad](https://github.com/cvi2snt/transcad), tree
`2c2b830f9b80d7987124c30375cdfc06b1850fb4`, contains website/static assets
and no model/training code. `references/official_repository_tree.json` records
the inspected tree. The complete paper HTML/text and representation figure are
saved in `references/` so that architecture claims can be checked locally.

## Published mechanisms retained

- Four actual PointNet++ set-abstraction stages: FPS, radius grouping, local
  shared PointNet and neighbor max pooling. Paper appendix C specifies point
  counts `(512,256,128,16)`, radii `(.1,.2,.4,.8)` and neighborhood counts
  `(64,64,64,32)`. Inputs contain xyz and normals. This implementation uses pure
  PyTorch rather than the paper's cited Pointnet2_PyTorch CUDA extensions.
- Nonautoregressive high-level learned queries decode LOOP/EXT/EOS. A three
  linear-layer MLP predicts types. GT types route features **only during
  training**; predicted types route free inference. No causal decoder, GT
  geometry input or autoregressive replacement is introduced.
- Both transformer decoders use 4 layers, 8 heads, width 256, FF width 512,
  dropout .1 by default. The primitive queries attend jointly to the complete
  routed set of loop embeddings, not separately to an isolated loop head.
- Loop primitives are type agnostic six coordinates `(sx,sy,mx,my,ex,ey)`.
  Figure 1 explicitly depicts a circle with `start=end` at the left diameter
  point and `mid` at the right diameter point. Lines have dummy midpoints;
  arcs have three actual points. There is no primitive type classification head.
- The extrusion decoder is a three linear-layer MLP predicting 11 parameter
  distributions. The four linear-layer **deterministic, unrestricted** loop
  refiner consumes loop embeddings plus predicted coordinate probabilities,
  and predicts six offsets per primitive. Offsets are added to argmax-quantized
  coordinates. No tanh bound, flow model, Ours decoder or shared Ours frontend
  is substituted for the native architecture.
- Four equally weighted losses: high-level CE, loop-coordinate CE,
  extrusion-parameter CE and refiner-offset MSE. The refiner's target is
  `unquantized_GT - predicted_quantized_coordinates`, following section 4.3's
  prose; the printed offset equation has inconsistent hats/stars. Refiner
  probabilities are not detached, so MSE also trains the classifier/encoder.
- Paper training recipe: 4096 points, Adam lr .001, batch 72, 100 epochs,
  2000-step linear warmup. No full training or reported paper accuracy is
  implied by the CPU smoke tests in this directory.

## Explicit implementation choices and task adaptations

The paper does not publish SA channel widths, head hidden widths, exact dummy
codes, padding/termination conventions or sequence capacities. We use SA widths
`(32,32,64)/(64,64,128)/(128,128,256)/(256,256,16)` for TransCAD, then project
the 16 point feature channels (section 6.1) to transformer width 256. All MLP
hidden layers use width 256 and ReLU. The reusable `PointNetPlusPlus` utility
defaults to output width 256; each baseline instantiates independent weights.
Capacities default to 16 high-level steps and 16 primitives/loop, with at least
one high-level slot reserved for EOS by the target codec. These are capacity
choices, not paper hyperparameters.

The refiner predicts offsets internally in normalized `[0,1]` sketch-coordinate
units and its MSE uses those units. Public `loop_offsets`/`loop_coords` convert
back to bin units by multiplying by 255; there is no clamp on either output.
This numeric convention is not specified by the paper, whose appendix D
describes normalized 2-D coordinates. It keeps the four equal-weight losses
comparable without adding a frozen stage or down-weighting the refiner.
The entire architecture trains jointly in a single stage, as the paper states
explicitly in the introduction and supplementary ablation discussion.

There are 256 valid coordinate bins and one dummy category (index 256), decoded
to value -1. A line's two midpoint coordinates are dummy; a padded primitive
has six dummy coordinates. All-dummy primitives terminate a loop in free
decoding. Padded coordinates inside active loops receive CE so the model learns
termination. Dummy coordinates and inactive branches receive no refiner MSE.
There is no extra primitive existence/type head. Circle/arc/line identity is
inferred from the **unrefined** discrete coordinates, then retained while the
continuous offsets refine geometry. A prediction with partial dummy endpoints
may be geometrically invalid; it is not replaced with a valid primitive.

The task conditions on current **and** goal clouds. A shared, independently
trained PointNet++ encodes both; trainable cloud-role embeddings distinguish
their meanings. A linear encoding of the sampled final-stage xyz centers
preserves their positions in the common frame (local PointNet++ features alone
are translation invariant). Optional `task_tokens[B,words]` use the same fixed
31-word vocabulary as other methods, padding ID 0, via a trainable embedding
and masked mean added to point tokens. The formal task uses 24 word slots.
No new GT task hint is constructed. These current/goal/language/position inputs
are task adaptations; the paper reconstructs one cloud without language.

If xyz-only clouds are supplied, nondifferentiable local kNN/PCA estimates
normals. This differs from the original paper's mesh-normal preprocessing
reference [35]. Passing `[B,N,6]` uses supplied normals. FPS begins from point
zero deterministically, radius grouping repeats an in-ball point for small
neighborhoods, and neighbor sizes cap to available points. These extension-free
operator choices may differ from the cited CUDA implementation numerically.
When the sample count covers the entire population, FPS returns all input
indices directly; this avoids iterative updates for the same complete set.

## Integration interface

```python
from external_baselines.transcad import TransCAD, TransCADConfig
from external_baselines.transcad.codec import from_deepcad, sampled_sequence, to_deepcad

model = TransCAD(TransCADConfig())
# current/goal: float [B,N,3|6], same normalized frame; task_tokens: long [B,24].
outputs = model(current, goal, task_tokens=task_tokens,
                target_types=targets["types"])
losses = model.loss(outputs, targets)
losses["loss"].backward()

# No target argument exists in sample; routes use predicted types.
sample = model.sample(current, goal, task_tokens=task_tokens)
vector = to_deepcad(sampled_sequence(sample, batch_index=0))
```

`NativeSequence.targets()` returns **unbatched** targets to stack:

| Target | Batched shape | Meaning |
|---|---|---|
| `types` | `[B,H]` | LOOP=0, EXT=1, EOS=2; optional -100 ignored |
| `loop_coords` | `[B,H,P,6]` | Integer bins 0..255, dummy=-1 |
| `loop_coords_float` | `[B,H,P,6]` | Continuous GT in bin units; dummy=-1 |
| `extrusion_params` | `[B,H,11]` | All native extrusion parameters |

Forward returns `type_logits[B,H,3]`, `loop_logits[B,H,P,6,257]`,
`extrusion_logits[B,H,11,256]`, `loop_offsets[B,H,P,6]`,
`loop_coords_quantized[B,H,P,6]`, `refined_loops[B,H,P,6]`,
`routed_types[B,H]`, `condition_embedding[B,256]` and
`high_embeddings[B,H,256]`. `loss` returns `loss`, `type_loss`, `loop_loss`,
`extrusion_loss`, `refiner_loss`. `sample` returns `types`, `loop_coords`
(continuous), `loop_coords_quantized`, inferred `primitive_kinds`,
`extrusion_params` and `condition_embedding`. Sampling temporarily uses eval
mode and restores the caller's mode. The returned condition embedding is a
mean of point tokens; the actual decoder attends to the individual role-tagged
tokens.

The codec uses the existing native DeepCAD 6-command IDs and 16 argument slots.
The extrusion mapping is exactly DeepCAD argument slots **5:16**:
`theta,phi,gamma,px,py,pz,size,e1,e2,boolean,extent` (or full row columns 6:17).
It retains predicted planes, booleans and extent categories for the common CAD
executor, without adding an Ours support-face head. Native loop closure shares
each primitive start with the previous end cyclically, as in the paper and
DeepCAD. Invalid circles/arcs, unknown commands, domain errors and capacity
overflow raise; the codec does not truncate or replace invalid geometry.
The native high-level sequence must contain a predicted EOS; conversion does
not silently supply a missing stop token.

For genuine refiner supervision, call `from_deepcad` with **continuous** bin-unit
coordinates and sweep parameters derived from raw GT geometry. This parser
accepts floats and `targets()` separately quantizes them. Already rounded input
vectors lose original endpoint quantization residuals and cannot recover them;
the refiner must not be evaluated as though those residuals were available.

## Reduced checks

Run from the project root with the existing torch environment:

```bash
/home/amax/anaconda3/envs/lfm/bin/python -m pytest -q tests/test_external_transcad.py
/home/amax/anaconda3/envs/lfm/bin/python -m external_baselines.transcad.smoke
/home/amax/anaconda3/envs/lfm/bin/python -m external_baselines.transcad.smoke --paper-architecture
```

The default smoke uses smaller widths/layers/point counts and is explicitly
distinct from the paper configuration. `--paper-architecture` retains paper
network widths/depths and SA settings but uses only 32 input points, a small
sequence capacity and one CPU optimizer update. Neither is a training run or
CAD validity/quality benchmark. The closed-loop runner must execute predictions
and resample the resulting geometry to assess that behavior.
