# DeepCAD continuation adaptation

Source: Wu et al., DeepCAD: A Deep Generative Network for Computer-Aided Design
Models, ICCV 2021, arXiv:2105.09492. The unmodified official autoencoder is
`third_party/DeepCAD`, https://github.com/rundiwu/DeepCAD,
commit `f7b350790a3bce0267a5345339fd09be0250c8cb`.

The official 4-layer encoder/4-layer decoder, width 256, 8 heads, FFN 512,
tanh latent 256, 6 commands and 16 independent 257-class parameter heads are
used. Loss and EOS masking follow the official CADLoss, with command weight 1
and argument weight 2. Geometry uses native 256-level numericalization.
The upstream three-position EOS-mask extension uses overlapping in-place
addition, rejected by PyTorch 2.4. The wrapper computes the same mask from a
snapshot with out-of-place addition; the official source is untouched.

The paper's point-cloud reconstruction path trains a PointNet++ to regress
the pretrained CAD autoencoder latent, with the autoencoder frozen. This
implementation preserves those two distinct training stages. It does not
score an autoencoder supplied with the ground-truth program as a point model.

The default `point_encoder_variant="official_pc2cad"` follows the official
`third_party/DeepCAD/pc2cad.py:57-140` PointNet2, also present in
`pc2cad_train.py`. Its first three local set-abstraction stages use
`(npoint,radius,nsample) = (512,.1,64)/(256,.2,64)/(128,.4,64)` and shared
MLP widths `(32,32,64)/(64,64,128)/(128,128,256)`. The fourth stage is
**GroupAll**, with widths `(256,512,1024)`, concatenated raw sampled xyz and
neighborhood maximum over every remaining point. It has no local radius or
16-point sampling stage and no global mean pooling. The official fully
connected regressor is `1024->512->256->256`, with LeakyReLU after the first
two linears and final Tanh. The upstream positional `nn.LeakyReLU(True)`
sets `negative_slope=1`, not `inplace=True`; this implementation preserves
that actual upstream computation. A reduced diagnostic AE latent width
changes only the last linear's output; the formal/default latent is 256.

Continuation adaptations: this independent DeepCAD encoder shares weights
between current and fixed final-goal 512-point XYZ+normal clouds. Supplied
normals add three first-stage input feature channels to the official xyz-only
input (grouped relative xyz plus normals: six channels). Their two global
embeddings and the existing shared 31-word/24-token hint embedding feed the
existing task-fusion MLP `3*256->512->256` with ReLU/Tanh. An explicit linear
embedding of current-minus-goal and goal cloud centroids is added to the
current embedding. These current/goal, normals, language and centroid inputs
and the fusion MLP adapt the original whole-object task; they are not claims
about the official pc2cad input or architecture. Point weights are independent
from TransCAD and Ours. PointNet++ operators use the existing extension-free
FPS/radius-grouping utilities; nearest in-ball grouping, padding small balls
and sampling the complete population directly may differ numerically from
the official CUDA extension. XYZ-only diagnostic input estimates PCA normals.

`point_encoder_variant="legacy_transcad"` retains the historical DeepCAD
wrapper's four local SA stages and mean pooling solely for compatibility.
When loading a checkpoint whose config lacks this field, `load_checkpoint`
selects that legacy architecture without changing the saved/returned payload.
New configs and checkpoints record the variant explicitly. Corrected point
training may import only the fully trained official autoencoder weights;
legacy point weights and optimizer state are not valid initializations for
the corrected point architecture.

The declared continuation experiment also adapts the point-training recipe:
512 points, 100 point epochs, batch 16 and Adam lr .001. Official pc2cad.py
instead declares 2048 points, 200 epochs and Adam lr .0001 with StepLR(50).
Architecture correspondence does not imply identical training hyperparameters.

The official whole-object task is adapted to one next edit at a time. Native
sketch planes, extrusion origins, sizes, signed heights and Boolean operation
are predicted. There is no support-face oracle, GT snapping, token repair or
fallback. Invalid predictions count as failures in the full 720 denominator.

The robust atan2 plane serializer in `native_codec.py` is an explicit
compatibility correction to the upstream quadrant ambiguity. Float and
quantized roundtrip coverage must be reported separately from prediction.
