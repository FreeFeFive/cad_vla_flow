# CDDM-PC implementation specification

Source: Pan et al., *Computer-Aided Design Generation by Cascaded Discrete
Diffusion Model*, arXiv:2605.05031v1 (6 May 2026), local PDF
`paper2cvpr1/cad design generation by cascaded discrete.pdf`.
This is a paper-based implementation plus continuation-task adaptation. It is
not the authors' released code or a claim of matching their reported scores.

## Paper-specified mechanisms and defaults

| Item | Setting/source |
|---|---|
| Native representation | DeepCAD L=0,A=1,C=2,EOS=3,SOL=4,EXT=5; 16 slots; 256 effective parameter bins; Section III-A/Table I |
| Slots | x,y,alpha,flag,r,theta,phi,gamma,px,py,pz,sketch_size,e1,e2,boolean,extent |
| Inactive slots | -1, omitted from flattened parameter diffusion; SOL/EOS have zero effective parameters; Section III-B |
| Cascade | Command diffusion, then parameter diffusion conditioned on clean/generated commands; Eqs.1--2/Algorithms1--2 |
| Command forward process | Absorbing symbol plus self-preserving/category transition; Eq.5 |
| Parameter forward process | Absorbing state wrapping coordinate Gaussian, dimension relative-scale, boolean empirical-prior kernels; Eqs.6--9 |
| Coordinate slots | x,y,theta,phi,gamma,px,py,pz; red entries in Table I |
| Dimension slots | alpha,r,sketch_size,e1,e2; green entries in Table I |
| Boolean slots | flag(2 values), boolean(4), extent(3); blue entries in Table I; ranges follow native DeepCAD |
| Reverse distribution | Exact mixture of tractable q(x[t-1]\|x[t],x0) with model clean-token probabilities; Eqs.10--11 |
| Time conditioning | LayerNorm/scale/shift stylization; Eq.12 |
| Command network | Global self-attention and point-condition cross-attention; Sections III-C/D |
| Parameter network | Global self-attention, per-command-instance local self-attention, command+point-condition cross-attention; Eqs.14--15/Fig.3 |
| Native model sizes | hidden 256; 8 command blocks/4 parameter blocks; T=100; Section IV-A |
| Native lengths | max command length 60; max effective parameter length 280; Section IV-A |
| Kernel constants | Coordinate variance=2.0; scale smoothness mu=1.0; Section IV-A |
| Native optimization | Adam, learning rate 4e-5, 100 epochs; Section IV-A. The public model API does not silently choose an optimizer. |
| Point conditioning | PointNet features into both stages; Section III-D |

Implementation matrices are row-stochastic (source,destination), the transpose
of the paper's column-stochastic notation. Scale kernel uses 1-based indices
inside `(i-j)/(i+j)` to avoid inventing a zero/zero convention. Boolean kernels
project invalid sources to the valid empirical prior, exactly as Eq.9; they
cannot transition into invalid destination categories. The absorbing state is
separate from inactive -1 padding.

Local attention is grouped by command *instance*, as Fig.3 and the prose state,
not by repeated command *type*. Distinct Line instances therefore do not share
a local-attention block. Global attention still connects all active parameters.

## Verified reference schedule and remaining mapping choice

Section IV-A cites LayoutDiffusion [27] (ICCV 2023, pp.7226--7236). Its correct
official source is `microsoft/LayoutGeneration`, commit
`1498ff300710b4fc204aece537582d37ca447fc7`, not the unrelated layout-to-image
repository with the same name. Its README title and all five authors match the
CDDM bibliography. The source, README, MIT license, commit and SHA256 receipts
are preserved under `reference/`.

The default `layoutdiffusion_type_schedule` reproduces `alpha_schedule` with
`matrix_policy=1`, specifically `at1`/`ct1` for type tokens. Cumulative retained
mass goes .99999 -> .9999 in the first 80% of steps, then .9999 -> .000009;
cumulative absorption goes .000009 -> .00009, then .00009 -> .9998. Per-step
coefficients are ratios/differences of those cumulative quantities. The small
remaining .0002 nonabsorbed mass at T is retained; sampling starts from the
absorbing state as in CDDM Algorithm2 and the cited approximation.

CDDM does not specify which LayoutDiffusion coefficient group is reused for
each CAD parameter family. We explicitly select the type-token late-category
schedule, matching CDDM's description that token categories change late. For
command Eq.5 the code preserves native a_t/c_t directly; parameter Eqs.6--9 use
a_t inside their base kernels and c_t for absorption. This mapping remains a
documented implementation choice, not proof of bitwise equivalence to an
unreleased CDDM author implementation. Tiny smoke schedules adapt one-element
segments by retaining the segment endpoint. Native 100-step coefficients match
the reference exactly. `power_control` retains the earlier explicit power
schedule solely as an optional schedule-sensitivity control, never the default.

## Implementation choices not fixed by CDDM

- 8 attention heads, FFN expansion 4, dropout .1, pre-normalization.
- Sinusoidal time features plus MLP implementing Eq.12's scale/shift.
- Pointwise 3->64->128->hidden PointNet MLP and global maximum. The CDDM paper
  names PointNet but does not specify this extractor's precise widths or T-Net.
- Time-uniform Monte Carlo mean of the two ELBOs, reconstruction CE at t=1.
- Default boolean priors are uniform for smoke construction only. Real training
  must call `estimate_boolean_priors` on training data and pass its counts into
  `CDDMConfig.boolean_priors`; absent parameter types use an explicit uniform
  fallback. Validation/test data must not estimate priors.
- All transition tables are deterministic nonpersistent buffers reconstructed
  from config/prior counts, avoiding redundant large checkpoint files.

## Continuation-task adaptations

- Encode both current and goal point clouds in a shared coordinate frame,
  preserving their roles through source embeddings. Their global features are
  fused for the parameter condition; both tokens condition the command model.
- Optional shared task hint `task_tokens[B,24]`, vocabulary size31 and padding0,
  enters through a learned masked-mean embedding in both stages. It carries the
  existing task prompt only; no future GT action is permitted at inference.
- Output `condition_embedding[B,hidden]` is exposed for the common task-support
  head. Native generation never reads support labels, GT command tokens, or
  future states during free inference.
- EOS ends generation; following commands are native EOS padding. No command
  repair, GT-informed retry, grammar correction, or invalid-geometry filtering
  is performed. Length overflow is an explicit failed prediction rather than
  hidden truncation. Changes to max lengths must be recorded as task adaptation.

## API

```python
from external_baselines.cddm import CDDMConfig, CascadedDiscreteDiffusion

priors = CascadedDiscreteDiffusion.estimate_boolean_priors(train_commands, train_parameters)
cfg = CDDMConfig(boolean_priors=priors)
model = CascadedDiscreteDiffusion(cfg)
result = model.loss(commands, parameters, current_points, goal_points,
                    task_tokens=task_tokens)
result['loss'].backward()
model.eval()
prediction = model.sample(current_points, goal_points, task_tokens=task_tokens)
```

Commands are int64 `[B,L]`; parameters int64 `[B,L,16]`; point clouds float
`[B,N,>=3]` (XYZ used); task tokens int64 `[B,T]`. Sample returns commands,
parameters with inactive -1 slots, and the condition embedding. `times[B]` and
`torch.Generator` arguments support controlled diagnostic tests. Small smoke
configs may reduce widths/layers/steps, but native 256-bin semantics remain.

## Validation status

CPU smoke exercises loss/backpropagation and genuinely free two-stage sampling.
`tests/test_external_cddm.py` checks stochastic matrices, absorbing endpoints,
invalid boolean states, exact Bayes mixture posterior, sampling frequencies,
native flatten/unflatten masks, local-instance masks, PointNet permutation
invariance, both condition branches, gradients, padding independence, and
free-output ranges. These checks demonstrate implementation integrity, not
trained CAD validity or paper-performance reproduction. Real training and
closed-loop CAD results belong in the shared experiment runner's run artifacts.
