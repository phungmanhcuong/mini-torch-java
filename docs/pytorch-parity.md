# How much of PyTorch is here

An inventory of PyTorch's CPU core against this library, one section per area. Each area has its own section and
its own owner; a row says what PyTorch has, whether it was here before the parity work started (version 0.3.1), and
whether it is here now. "yes" means the result and the gradients are checked against real PyTorch; "part" means
some options are missing, and the note says which; "no" means it is not here.

## torch.nn

Checked against PyTorch 2.15 (CPU). The values PyTorch gave are recorded by `tools/record_nn.py` in
`src/test/resources/nn/`; the Java tests read those files and do not need Python. Every layer, activation and loss
added here is tested against PyTorch's result and gradients, and its gradients a second time against finite
differences (the calculation runs in 32-bit floats, the only number type here; the differences are summed in 64-bit).

### Module

| PyTorch | Here | Before | Now | Notes |
|---|---|---|---|---|
| `parameters()`, `named_parameters()` | `parameters()`, `namedParameters()` | yes | yes | |
| `children()`, `named_children()` | `children()`, `namedChildren()` | part | yes | |
| `modules()`, `named_modules()` | `modules()`, `namedModules()` | part | yes | |
| `buffers()`, `named_buffers()` | `buffers()`, `namedBuffers()` | no | yes | |
| `train()`, `eval()` | `train()`, `eval()` | yes | yes | |
| `zero_grad()` | `zeroGrad()` | yes | yes | |
| `state_dict()` | `stateDict()` | yes | yes | |
| `load_state_dict(strict=...)` | `loadStateDict(state, strict)` | yes | yes | |
| `register_buffer` | `registerBuffer` | yes | part | every buffer is saved (no `persistent=False`) |
| `apply(fn)` | `apply(action)` | no | yes | |
| `requires_grad_()` | `requiresGrad(wanted)` | no | yes | |
| hooks, `to()`, `half()`, `double()` | | no | no | one number type, one device |

### Containers

| PyTorch | Here | Before | Now | Notes |
|---|---|---|---|---|
| `Sequential` | `Sequential` | yes | yes | `append` is new |
| `ModuleList` | `ModuleList` | no | yes | |
| `ModuleDict` | `ModuleDict` | no | yes | |
| `ParameterList` | `ParameterList` | no | yes | |
| `ParameterDict` | | no | no | |

### Layers

| PyTorch | Here | Before | Now | Notes |
|---|---|---|---|---|
| `Linear` | `Linear` | yes | yes | |
| `Bilinear` | `Bilinear`, `Functional.bilinear` | no | yes | |
| `Embedding` | `Embedding` | part | yes | with `padding_idx` (also negative); no `max_norm`, no sparse gradients |
| `Conv1d` | `Conv1d`, `Functional.conv1d` | no | yes | stride, padding, dilation, groups; no `padding="same"`, no padding modes other than zeros |
| `Conv2d` | `Conv2d` | part | yes | stride, padding and dilation per side, groups; no `padding="same"`, no padding modes other than zeros |
| `ConvTranspose1d`, `ConvTranspose2d` | the same names, `Functional.convTranspose1d`, `convTranspose2d` | no | yes | stride, padding, output padding, groups, dilation; no `output_size` argument to `forward` |
| `MaxPool2d` | `MaxPool2d` | part | yes | per-side settings, dilation, ceil mode; no `return_indices` |
| `MaxPool1d`, `AvgPool1d`, `AvgPool2d` | the same names, and `Functional.maxPool1d`, `avgPool1d`, `avgPool2d` | no | yes | ceil mode, `count_include_pad`; no `divisor_override` |
| `AdaptiveAvgPool1d`, `AdaptiveAvgPool2d` | the same names, and `Functional.adaptiveAvgPool1d`, `adaptiveAvgPool2d` | no | yes | |
| `BatchNorm1d` | `BatchNorm1d` | no | yes | (batch, features) and (batch, channels, length); running numbers as in PyTorch |
| `BatchNorm2d` | `BatchNorm2d` | yes | yes | running numbers as in PyTorch |
| `LayerNorm` | `LayerNorm` | part | yes | over one or several last axes; `elementwise_affine` and `bias` |
| `GroupNorm` | `GroupNorm`, `Functional.groupNorm` | no | yes | with or without `affine` |
| `RMSNorm` | `RMSNorm` | yes | yes | |
| `Dropout` | `Dropout` | yes | yes | |
| `Flatten` | `Flatten` | part | yes | with `start_dim` and `end_dim` |
| `Identity` | `Identity` | no | yes | |
| `RNN`, `LSTM`, `GRU` | the same names, results in `RnnOutput` | no | yes | layers, both directions, `batch_first`, dropout between layers, no bias, starting states, one unbatched sequence; no `proj_size`, no packed sequences, no `RNNCell`, `LSTMCell`, `GRUCell` |
| `MultiheadAttention` | `MultiheadAttention` | no | yes | PyTorch's weight names; `key_padding_mask`, `attn_mask` (to add; (L, S) or (batch * heads, L, S)), causal, weights per head or averaged, `batch_first`, dropout; no `kdim`/`vdim`, `add_bias_kv`, `add_zero_attn` |
| `TransformerEncoderLayer` | `TransformerEncoderLayer` | no | yes | relu or gelu, `norm_first`, `batch_first`, `bias`, masks, causal; no `TransformerEncoder` stack, no decoder |

### Activations

| PyTorch | Here | Before | Now | Notes |
|---|---|---|---|---|
| `ReLU`, `Tanh`, `Sigmoid`, `SiLU` | the same names | yes | yes | |
| `Softmax`, `LogSoftmax` | `Softmax`, `LogSoftmax` | part | yes | layer classes are new |
| `GELU` (exact and tanh) | `GELU`, `Functional.gelu` | no | yes | `new GELU("tanh")` for the tanh form |
| `LeakyReLU`, `ELU`, `Softplus`, `Mish`, `Hardswish` | the same names, and `Functional.leakyRelu`, `elu`, `softplus`, `mish`, `hardswish` | no | yes | with `negative_slope`, `alpha`, `beta` and `threshold` |
| `ReLU6`, `Hardtanh`, `Hardsigmoid`, `SELU`, `CELU`, `PReLU`, `Softsign`, `LogSigmoid` and others | | no | no | |

### Functions (`torch.nn.functional`)

| PyTorch | Here | Before | Now | Notes |
|---|---|---|---|---|
| `F.linear`, `F.embedding`, `F.layer_norm`, `F.rms_norm`, `F.dropout`, `F.conv2d`, `F.max_pool2d` | `Functional.*` | yes | yes | with the limits of the layers above |
| `F.conv1d`, `F.conv_transpose1d`, `F.conv_transpose2d`, `F.max_pool1d`, `F.avg_pool1d`, `F.avg_pool2d`, `F.adaptive_avg_pool1d`, `F.adaptive_avg_pool2d` | `Functional.*` | no | yes | |
| `F.scaled_dot_product_attention` | `Functional.scaledDotProductAttention` | no | yes | mask to add, causal, dropout, `scale`; yes/no masks must be turned into 0 and -infinity first; no `enable_gqa` |
| `F.pad` | `Functional.pad` | no | yes | constant (also negative, to cut), reflect, replicate, circular |
| `F.one_hot` | `Functional.oneHot` | no | yes | gives 32-bit floats, not whole numbers |
| `F.normalize` | `Functional.normalize` | no | yes | any `p`, `dim`, `eps` |

### Losses

| PyTorch | Here | Before | Now | Notes |
|---|---|---|---|---|
| `MSELoss` | `MSELoss` | part | yes | |
| `L1Loss`, `SmoothL1Loss`, `HuberLoss` | the same names | no | yes | with `beta` and `delta` |
| `CrossEntropyLoss` | `CrossEntropyLoss` | part | part | class weights, `ignore_index`, label smoothing, class numbers or probabilities as the target; scores of shape (rows, classes) only |
| `NLLLoss` | `NLLLoss` | no | part | class weights, `ignore_index`; shape (rows, classes) only |
| `BCELoss`, `BCEWithLogitsLoss` | the same names | no | yes | with `weight` and `pos_weight` |
| `KLDivLoss` | `KLDivLoss` | no | yes | with `log_target` and "batchmean" |
| `CosineEmbeddingLoss`, `MarginRankingLoss` | the same names | no | yes | |
| `reduction` | `Reduction.NONE`, `MEAN`, `SUM` | no | yes | for every loss above |
| `TripletMarginLoss`, `CTCLoss`, `PoissonNLLLoss`, `GaussianNLLLoss`, `HingeEmbeddingLoss`, `MultiMarginLoss` and others | | no | no | |

Each loss is also a function: `Functional.mseLoss`, `l1Loss`, `smoothL1Loss`, `huberLoss`, `crossEntropy`, `nllLoss`,
`binaryCrossEntropy`, `binaryCrossEntropyWithLogits`, `klDiv`, `cosineEmbeddingLoss`, `marginRankingLoss`. The loss
classes are plain classes, not modules: they hold no weights. For BCE, BCE with logits and KL no gradient flows
to the target.

### Starting weights (`torch.nn.init`)

| PyTorch | Here | Before | Now | Notes |
|---|---|---|---|---|
| `uniform_`, `normal_`, `constant_` | `Init.uniform`, `Init.normal`, `Init.constant` | yes | yes | |
| `zeros_`, `ones_` | `Init.zeros`, `Init.ones` | no | yes | |
| `xavier_uniform_`, `xavier_normal_` | `Init.xavierUniform`, `Init.xavierNormal` | no | yes | with `gain` |
| `kaiming_uniform_`, `kaiming_normal_` | `Init.kaimingUniform`, `Init.kaimingNormal` | no | yes | `a`, fan in or fan out, the activation's name |
| `orthogonal_` | `Init.orthogonal` | no | yes | with `gain` |
| `trunc_normal_` | `Init.truncNormal` | no | yes | |
| `calculate_gain` | `Init.calculateGain` | no | yes | |
| `eye_`, `dirac_`, `sparse_` | | no | no | |

The numbers come from Java's random generator, so they are not PyTorch's numbers one by one; the tests compare how
60,000 of them are spread (mean, spread, ends, five cut points) with 60,000 from PyTorch, for every function above and
for the starting weights of every layer.

### Helpers (`torch.nn.utils`)

| PyTorch | Here | Before | Now | Notes |
|---|---|---|---|---|
| `clip_grad_norm_` | `Utils.clipGradNorm` | yes | yes | |
| `clip_grad_value_` | `Utils.clipGradValue` | no | yes | |
| `parameters_to_vector`, `vector_to_parameters` | `Utils.parametersToVector`, `Utils.vectorToParameters` | no | yes | |

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md) · [Parity](pytorch-parity.md)
