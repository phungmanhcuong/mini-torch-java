# Parity with PyTorch's CPU eager core

What PyTorch has, and what mini-torch-java has of it. One section per area; each section is kept by the work on
that area. Tensor operations and autograd: **have** (PyTorch's behaviour, checked against PyTorch), **partial**
(works, with the limits the row names), **missing**; priority **high** (a normal PyTorch program needs it),
**medium**, **low**. torch.nn: a row says whether it was here before the parity work started (version 0.3.1) and
whether it is here now; "yes" means the result and the gradients are checked against real PyTorch, "part" means
some options are missing (the note says which), "no" means it is not here. torch.optim and the rest of
training: its own status words and priorities, at the top of its section.

Sections: [Tensor operations and autograd](#tensor-operations-and-autograd), [torch.nn](#torchnn),
[torch.optim, lr_scheduler, utils.data, saving and loading, training helpers](#torchoptim-lr_scheduler-utilsdata-saving-and-loading-training-helpers).

## Tensor operations and autograd

Inventory of 2026-12-09, against PyTorch 2.15 (CPU). The column "Status" is the state of `main`; a row changes
when the pull request that changes it merges.

### Creation

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `torch.tensor(data)` | have | high | `Torch.tensor(float...)`, `float[][]`, `(float[], shape)`, `Torch.scalar`; `Torch.tensor(double[] / long[] / int[] / boolean[], shape...)` and `Torch.scalar(value, dtype)` for the other kinds |
| `torch.zeros`, `ones` | have | high | any kind: `Torch.zeros(new int[] {2, 3}, DType.INT64)` |
| `torch.full` | have | high | `Torch.full(int[] shape, value)`, and with a `DType` |
| `torch.arange(end)` | have | high | `arange(end)`, `arange(start, end, step)` (FLOAT32), and with a `DType` |
| `torch.linspace`, `logspace` | have | high | |
| `torch.eye` | have | high | |
| `torch.zeros_like`, `ones_like`, `full_like`, `rand_like`, `randn_like` | have | high | `Torch.zerosLike(x)`, ...; the kind of x stays |
| `torch.empty` | missing | low | Java arrays start at 0, so it would be `zeros` |
| `torch.rand`, `randn` | have | high | also FLOAT64 and from a `Generator`; Java's generator: same seed, same numbers, but not PyTorch's numbers |
| `torch.randint` | have | high | INT64; from a `Generator`, PyTorch's numbers for its seed |
| `torch.randperm` | partial | medium | gives an `int[]`; Java's generator; from a `Generator`, PyTorch's order for its seed |
| `torch.Generator`, `manual_seed` | have | high | `new Generator().manualSeed(42)`, PyTorch's default seed and mt19937 stream (see torch.optim's section); `rand`, `randn`, `normal`, `bernoulli` from it are Java's numbers |
| `torch.normal`, `bernoulli`, `multinomial` | have | medium | `normal(mean, std, shape)` with numbers; `multinomial` from a `Generator`: PyTorch's picks for its seed |
| `torch.from_numpy`, `as_tensor`, `clone` | partial | medium | `x.clone()`, with gradient |

### Number types (dtypes)

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `float32` | have | high | the default; keeps the fast loops |
| `float64` | have | high | `DType.FLOAT64`; every operation and every gradient |
| `int64` | partial | high | `DType.INT64`; exact up to 2^53, no wrap-around; the layers still take `int[]` |
| `bool` | have | high | `DType.BOOL` |
| `int32`, `int16`, `int8`, `uint8`, `float16`, `bfloat16`, complex | missing | low | |
| `x.to(dtype)`, `x.float()`, `double()`, `long()`, `bool()` | have | high | `x.to(DType.FLOAT64)`; `float`, `double` and `long` are Java keywords, so there is only `to` |
| `x.dtype`, `is_floating_point` | have | high | `x.dtype()`, `x.dtype().isFloatingPoint()` |
| Type promotion (`int64 + float32`, tensor with a plain number, `/` of whole numbers) | have | high | a Java `int`/`long` argument counts as PyTorch's whole number, a `double` as its float: `x.add(2)` keeps INT64, `x.add(2.0)` gives FLOAT32 |
| `torch.set_default_dtype` | missing | low | |

### Shape

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `reshape` | have | high | shares the numbers, like a view |
| `view` | have | high | `x.view(...)`: the same as `reshape`, which always shares the numbers here |
| `permute`, `transpose`, `t` | have | high | they copy; PyTorch makes a view |
| `squeeze`, `unsqueeze` | have | high | |
| `flatten` | have | high | `flatten()`, `flatten(start)`, `flatten(start, end)` |
| `unflatten` | have | high | |
| `expand`, `expand_as`, `broadcast_to` | have | high | copies, not views |
| `repeat`, `repeat_interleave`, `tile` | have | medium | `repeatInterleave` with one count and an axis |
| `cat`, `stack` | have | high | |
| `split`, `chunk`, `unbind` | have | high | a `List<Tensor>` |
| `narrow` | have | high | |
| `gather` | have | high | INT64 index |
| `scatter`, `scatter_add` | have | high | out of place; no `reduce=`; `scatter_reduce` missing |
| `index_select` | have | high | the index is an `int[]` or an INT64 tensor |
| `masked_fill` | have | high | `x.maskedFill(mask, value)`; the mask is BOOL and broadcasts |
| `masked_select`, `nonzero` | have | medium | |
| `where` | have | high | `Torch.where(condition, a, b)`, `a.where(condition, b or number)` |
| `tril`, `triu` | have | high | |
| `roll`, `flip` | have | high | |
| `movedim`, `swapaxes` | have | medium | `movedim` with one axis |
| `diag`, `diagonal` | have | medium | |
| `take`, `take_along_dim` | missing | low | |
| `unfold`, `as_strided` | missing | low | |
| Views that share numbers with their source | partial | medium | reshape, view, flatten, squeeze, unsqueeze, detach share; the others (expand, slice, select, ...) copy |

### Indexing and slicing

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `x[i]` (one entry, the axis goes) | have | high | `x.select(dim, i)`; negative places count from the end |
| `x[a:b]`, `x[:, a:b]` | have | high | `slice(dim, start, end, step)`, Python's rules; one axis per call |
| `x[a:b:step]` | have | high | `slice(dim, start, end, step)`; no negative step, as in PyTorch |
| `x[..., i]`, `x[None]` | missing | medium | |
| `x[index_tensor]`, `x[rows, cols]` | partial | high | one axis with `indexSelect`, `gather` |
| `x[mask]` | have | medium | `x.maskedSelect(mask)` |
| `x[...] = value` (assignment) | have | high | PyTorch's functions: `x.sliceScatter(v, dim, a, b, step)` (`x[:, a:b] = v`), `x.selectScatter(v, dim, i)` (`x[:, i] = v`), `indexCopy`, `indexFill`, `indexAdd` and their in-place `_` forms; `x.maskedFill_(mask, v)` for `x[mask] = v` |

### Broadcasting

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| In `+ - * /` | have | high | |
| In `matmul` (the axes in front) | have | high | |
| In comparisons, `where`, `masked_fill`, `pow`, `maximum`, `lerp` and the rest | have | high | |
| `torch.broadcast_tensors`, `broadcast_shapes` | missing | low | `Shape.broadcast` gives the shape |

### Number-by-number math

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `add`, `sub`, `mul`, `div`, `neg` | have | high | tensor or plain number |
| `pow(number)` | have | high | |
| `pow(tensor)`, `number ** tensor` | have | high | `x.pow(tensor)`, `Torch.pow(2.0, x)` |
| `exp`, `log`, `sqrt`, `abs`, `tanh`, `sigmoid`, `relu`, `silu` | have | high | |
| `log2`, `log10`, `log1p`, `expm1`, `exp2` | have | high | these and the rows below run plain 64-bit loops, FLOAT32 too |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `asinh`, `acosh`, `atanh` | have | high | |
| `atan2`, `hypot` | have | medium | |
| `rsqrt`, `reciprocal`, `square` | have | high | |
| `floor`, `ceil`, `round`, `trunc`, `frac` | have | high | `round` to even; no `decimals` |
| `sign`, `sgn` | have | high | `sign`; `sgn` is the same for real numbers |
| `clamp`, `clip` | have | high | `clamp(min, max)`, `clampMin`, `clampMax` with numbers; no tensor bounds |
| `maximum`, `minimum`, `fmax`, `fmin` | partial | high | `maximum`, `minimum`; no `fmax`, `fmin` |
| `lerp` | have | high | weight a number or a tensor |
| `fmod`, `remainder`, `floor_divide` | have | medium | tensor divisors |
| `erf`, `erfc`, `erfinv`, `lgamma`, `digamma` | partial | medium | `erf`, `erfc` |
| `eq`, `ne`, `lt`, `le`, `gt`, `ge` | have | high | a tensor or a number; BOOL result |
| `logical_and`, `logical_or`, `logical_not`, `logical_xor` | have | high | |
| `isnan`, `isinf`, `isfinite`, `nan_to_num` | have | high | |
| `torch.equal`, `allclose`, `isclose` | have | high | |
| Bit operations (`bitwise_and`, shifts) | missing | low | |
| `softmax`, `log_softmax` | have | high | |

### Reductions

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `sum()`, `sum(dim, keepdim)` | have | high | one axis per call |
| `sum(dims)` over several axes | have | high | `sum(int[] dims, keepDim)`, `mean(int[] dims, keepDim)` |
| `mean()`, `mean(dim, keepdim)` | have | high | one axis per call |
| `var`, `std` with `correction` | have | high | `var()`, `var(dim)`, `var(int[] dims, correction, keepDim)`; the same for `std` |
| `max()`, `max(dim)` | have | high | `max(dim)` gives the values; `maxWithIndices(dim, keepDim)` both (a `ValuesIndices`) |
| `max(dim)` with the places, `min()`, `min(dim)` | have | high | `min()`, `min(dim)`, `minWithIndices(dim, keepDim)` |
| `amax`, `amin` | have | medium | ties share the gradient, as in PyTorch |
| `argmax` | have | high | `int`, `int[]`, or `argmax(dim, keepDim)` as an INT64 tensor |
| `argmin` | have | high | as `argmax` |
| `prod` | have | high | exact gradient next to zeros |
| `cumsum` | have | high | |
| `cumprod`, `cummax`, `cummin` | partial | medium | `cumprod`; no `cummax`, `cummin` |
| `logsumexp` | have | high | one or several axes |
| `norm`, `linalg.vector_norm` | have | high | `norm(p, dims, keepDim)`: any p, infinity, 0; no matrix norms |
| `all`, `any` | have | high | |
| `topk` | have | high | always sorted |
| `sort`, `argsort` | have | high | stable; a NaN counts as the biggest |
| `median`, `quantile`, `mode`, `kthvalue` | missing | low | |
| `count_nonzero`, `unique`, `bincount`, `histc` | partial | low | `countNonzero` |

### Matrix products

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `matmul` with broadcasting, one-axis sides | have | high | the fast paths (vector module, threads) are here |
| `mm`, `bmm` | have | high | `matmul` does the work, with the strict shapes checked |
| `mv`, `dot`, `outer` | have | high | also `trace` |
| `einsum` | have | high | `Torch.einsum(eq, inputs...)`: any number of inputs, diagonals, implicit output, `...`, size-1 broadcasting; pairs run through `matmul` |
| `tensordot`, `kron`, `cross` | missing | low | |
| `baddbmm`, `addmm`, `addmv` | missing | low | |
| `torch.linalg` (`inv`, `solve`, `det`, `svd`, `qr`, `cholesky`) | missing | low | |

### Autograd

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `requires_grad`, `requires_grad_()` | have | high | |
| `backward()` | have | high | |
| `backward(gradient=...)` | have | high | |
| Gradients add up over calls; `zero_grad` | have | high | |
| `torch.no_grad()` | have | high | per thread |
| `torch.enable_grad()`, `set_grad_enabled`, `is_grad_enabled` | have | high | `Torch.enableGrad()`, `setGradEnabled(on)` (a `GradMode` to close), `isGradEnabled()`; per thread |
| `detach()` | have | high | |
| `retain_graph` | partial | medium | the graph is always kept; a second `backward()` is allowed |
| `torch.autograd.grad` | partial | high | `Autograd.grad(output, inputs...)`, with `grad_outputs` and `allow_unused`; no `create_graph`; one output |
| `tensor.register_hook` | have | high | `x.registerHook(g -> ...)`, a `RemovableHandle`; runs in `Autograd.grad` too |
| `retain_grad()`, `is_leaf`, `grad_fn` | partial | high | `retainGrad()`, `retainsGrad()`, `isLeaf()`; no `grad_fn` object |
| `torch.autograd.gradcheck` | have | high | `Autograd.gradcheck(f, inputs...)`: full Jacobian against central differences in FLOAT64, PyTorch's defaults |
| `create_graph` (gradients of gradients) | missing | low | a pass-back function works on arrays, not on tensors |
| `torch.autograd.Function` (your own operation) | have | medium | `Tensor.result(data, shape, parents, passBack)`; for any kind `Tensor.result(values, dtype, shape, parents, wideBack)` |
| `torch.autograd.functional.jacobian`, `hessian`, `vjp`, `jvp` | missing | low | |
| Forward mode, `torch.func` | missing | low | |
| Anomaly detection | missing | low | |

### In-place operations

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `add_`, `sub_`, `mul_`, `div_`, `clamp_`, `fill_`, `zero_`, `copy_` and the rest | have | high | those, and `pow_`, `neg_`, `abs_`, `exp_`, `log_`, `sqrt_`, `relu_`, `sigmoid_`, `tanh_`, `maskedFill_`, `indexCopy_`, `indexAdd_`, `indexFill_` |
| Version counter: a changed tensor that a gradient still needs is refused | have | high | `x.version()`; stricter than PyTorch for results of ordinary operations (see differences) |
| In-place on a leaf that requires a gradient is refused | have | high | allowed inside `noGrad()` |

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
| `register_buffer` | `registerBuffer` | yes | yes | with `persistent` |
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
| `CrossEntropyLoss` | `CrossEntropyLoss` | part | yes | class weights, `ignore_index`, label smoothing, class numbers or probabilities as the target; scores (rows, classes) or (rows, classes, d1, ...) |
| `NLLLoss` | `NLLLoss` | no | yes | class weights, `ignore_index`; (rows, classes) or (rows, classes, d1, ...) |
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

<!-- optim:start -->
## torch.optim, lr_scheduler, utils.data, saving and loading, training helpers

Status words: **yes** (there, checked against PyTorch), **partly** (there, with the gap named), **no** (not there).
Priority: 1 = most training programs need it, 2 = common, 3 = rare.

How it is checked: `tools/record_optim_parity.py` trains one small problem (least squares, 8 examples) in PyTorch
for 12 steps with each optimizer and writes the weights after every step, and the optimizer's state at the end,
to `src/test/resources/parity/optim/`. The Java tests start from the same numbers, find their own gradients, and
must have PyTorch's weights after every step (within 1 part in 100,000) and PyTorch's state at the end.

### Optimizer base (`torch.optim.Optimizer`)

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `step()`, `zero_grad()` | yes | yes | 1 |
| `zero_grad(set_to_none=False)`: zeros in place of no gradient | no (always none) | yes: `zeroGrad(false)` | 3 |
| `param_groups` with options per group (`lr`, `weight_decay`, ...) | no: one list, one `lr` | yes: `paramGroups()`, `ParamGroup` (`betas` is `beta1`, `beta2`) | 1 |
| `add_param_group` | no | yes: `addParamGroup(parameters, Map.of("lr", 0.1))` | 2 |
| `state_dict()`, `load_state_dict()` (to stop and resume training) | no | yes: PyTorch's names; a resumed run gives the same weights bit for bit | 1 |
| `maximize` | no | yes: a group's switch `"maximize"` | 3 |
| `step(closure)` (needed only by LBFGS) | no | no | 3 |
| `foreach`, `fused`, `capturable`, `differentiable` (speed and GPU switches) | not needed on the CPU | not needed | - |

### Optimizers

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `SGD`: momentum, weight decay | yes | yes | 1 |
| `SGD`: dampening, Nesterov momentum | no | yes | 1 |
| `Adam`, `AdamW` (32-bit vector loop) | yes | yes | 1 |
| `Adam`, `AdamW`: amsgrad | no | yes (plain loop, not the vector one) | 2 |
| `RMSprop` (momentum, centered) | no | yes | 1 |
| `Adagrad` | no | yes | 2 |
| `Adadelta` | no | yes | 2 |
| `Adamax` | no | yes | 2 |
| `NAdam` (also with decoupled weight decay) | no | yes | 2 |
| `RAdam` (also with decoupled weight decay) | no | yes | 2 |
| `ASGD`, `Rprop`, `LBFGS`, `SparseAdam`, `Adafactor` | no | no | 3 |

### Learning-rate schedules (`torch.optim.lr_scheduler`)

Checked on an optimizer with two groups: every group's rate, `get_last_lr()` and momentum when the schedule is
made and after each of 14 steps (30 cases, within 1 part in a million million), four training runs with a schedule
weight by weight, and a stopped and resumed schedule against an unbroken one.

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `StepLR` | yes (no `get_last_lr`, no state) | yes | 1 |
| `get_last_lr()`, `state_dict()`, `load_state_dict()`, `last_epoch` | no | yes: `getLastLr()`, `stateDict()`, `loadStateDict()`, `lastEpoch()`; the state holds counters and rates, not the schedule's own settings | 1 |
| `MultiStepLR` | no | yes | 1 |
| `ExponentialLR` | no | yes | 1 |
| `CosineAnnealingLR` | no | yes | 1 |
| `CosineAnnealingWarmRestarts` | no | yes (whole epochs only) | 2 |
| `LinearLR` (warm-up) | no | yes | 1 |
| `ConstantLR` | no | yes | 2 |
| `LambdaLR` | no | yes (one function, or one per group) | 1 |
| `OneCycleLR` (also moves the momentum) | no | yes: cos and linear, three phases, momentum or beta1, a highest rate per group | 1 |
| `ReduceLROnPlateau` | no | yes: `step(value)`; one lowest rate for all groups | 1 |
| `SequentialLR`, `ChainedScheduler` | no | yes | 1 |
| `MultiplicativeLR`, `PolynomialLR` | no | yes | 3 |
| `step(epoch)` (deprecated in PyTorch), the constructor argument `last_epoch` | no | no: resume with `loadStateDict` | 3 |
| `CyclicLR` | no | no | 3 |

### Data (`torch.utils.data`)

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `Dataset`, `TensorDataset` | yes | yes | 1 |
| `DataLoader`: `batch_size`, `shuffle` | yes (Java's random order, not PyTorch's) | yes, PyTorch's order | 1 |
| `DataLoader`: `drop_last` | no | yes | 1 |
| `DataLoader`: `collate_fn` | no (always stacks) | yes (`Tensor[]` in and out; default stacks) | 2 |
| `DataLoader`: `sampler`, `batch_sampler`, `generator` | no | yes (`DataLoader.builder`) | 2 |
| `DataLoader`: the same order as PyTorch for the same seed | no | yes: every epoch, and the generator ends where PyTorch's does (`tools/record_data_parity.py`); a sampler draws a whole pass at its start, PyTorch draws as it goes | 2 |
| `Subset`, `ConcatDataset`, `random_split` (sizes or shares) | no | yes, PyTorch's parts for a seed | 1 |
| `SequentialSampler`, `RandomSampler` (`replacement`, `num_samples`), `BatchSampler` | no | yes, PyTorch's orders | 2 |
| `SubsetRandomSampler`, `WeightedRandomSampler` | no | yes, PyTorch's picks | 2 |
| `IterableDataset`, `num_workers`, `pin_memory`, `DistributedSampler` | no | no | 3 |

### Saving and loading

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| A model's `state_dict` in a file (safetensors, 32-bit floats out; F16, BF16, F32, F64, I32, I64 in) | yes | yes | 1 |
| Reading a file written by Python's `safetensors` | yes (one file in the tests) | yes | 1 |
| Notes in the file (`__metadata__`) | read and dropped | read and written (`Safetensors.read`, `save(tensors, notes, file)`) | 2 |
| A training checkpoint: model, optimizer, schedule and counters in one file (`torch.save` of a dict) | no | yes: `Checkpoint.save/load`, a safetensors file with the tree as JSON in its notes; `tools/checkpoint.py` reads and writes it in Python and converts the optimizer state, and a run PyTorch saved goes on here with PyTorch's weights at every step (Adam+StepLR, NAdam+OneCycleLR, SGD+ReduceLROnPlateau) | 1 |
| Reading PyTorch's own `.pt` file (zip with pickle) | no | no (save from Python with `tools/checkpoint.py` instead) | 2 |

### Random numbers and training helpers

| PyTorch | At 0.3.1 | Now | Priority |
|---|---|---|---|
| `torch.manual_seed`: the same numbers on every run | yes (Java's generator) | yes; the data side gets PyTorch's numbers, `randn`/`rand` still Java's | 1 |
| `torch.Generator` (its own stream of random numbers, PyTorch's numbers for a seed) | no | yes: mt19937, `randperm`, `randint`, int64 `random_`, `multinomial` as PyTorch's CPU code; no `randn`/`rand` from it yet | 2 |
| `clip_grad_norm_` before `optimizer.step()` | yes | yes | 1 |
| `clip_grad_value_` | no | no | 2 |
| A full training loop as an example (loader, schedule, clipping, checkpoint; no mixed precision) | partly: `Digits.java` cuts batches by hand | yes: `TrainLoop.java` (stopped and resumed, it ends with the numbers of a run that never stopped) | 1 |
<!-- optim:end -->

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
