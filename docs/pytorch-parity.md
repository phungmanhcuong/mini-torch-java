# Parity with PyTorch's CPU eager core

What PyTorch has, and what mini-torch-java has of it. One section per area; each section is kept by the work on
that area. Status: **have** (PyTorch's behaviour, checked against PyTorch), **partial** (works, with the limits the
row names), **missing**. Priority: **high** (a normal PyTorch program needs it), **medium**, **low**.

Sections: [Tensor operations and autograd](#tensor-operations-and-autograd).

## Tensor operations and autograd

Inventory of 2026-12-09, against PyTorch 2.15 (CPU). The column "Status" is the state of `main`; a row changes
when the pull request that changes it merges.

### Creation

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `torch.tensor(data)` | have | high | `Torch.tensor(float...)`, `float[][]`, `(float[], shape)`, `Torch.scalar`; `Torch.tensor(double[] / long[] / int[] / boolean[], shape...)` and `Torch.scalar(value, dtype)` for the other kinds |
| `torch.zeros`, `ones` | have | high | |
| `torch.full` | have | high | `Torch.full(int[] shape, value)` |
| `torch.arange(end)` | partial | high | only `arange(end)`; no start, step, dtype |
| `torch.linspace`, `logspace` | missing | high | |
| `torch.eye` | missing | high | |
| `torch.zeros_like`, `ones_like`, `full_like`, `rand_like`, `randn_like` | missing | high | |
| `torch.empty` | missing | low | Java arrays start at 0, so it would be `zeros` |
| `torch.rand`, `randn` | partial | high | Java's generator: same seed, same numbers, but not PyTorch's numbers |
| `torch.randint` | missing | high | |
| `torch.randperm` | partial | medium | gives an `int[]`; Java's generator |
| `torch.Generator`, `manual_seed` | partial | high | one global generator, `Torch.manualSeed`; no generator object; not PyTorch's stream |
| `torch.normal`, `bernoulli`, `multinomial` | missing | medium | |
| `torch.from_numpy`, `as_tensor`, `clone` | missing | medium | `clone` is the one that matters here |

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
| `view` | missing | high | `reshape` does the same here |
| `permute`, `transpose`, `t` | have | high | they copy; PyTorch makes a view |
| `squeeze`, `unsqueeze` | have | high | |
| `flatten` | partial | high | `flatten()`, `flatten(start)`; no end axis |
| `unflatten` | missing | high | |
| `expand`, `expand_as`, `broadcast_to` | missing | high | |
| `repeat`, `repeat_interleave`, `tile` | missing | medium | |
| `cat`, `stack` | have | high | |
| `split`, `chunk`, `unbind` | missing | high | |
| `narrow` | partial | high | `slice(dim, start, end)` does it |
| `gather` | missing | high | |
| `scatter`, `scatter_add` | missing | high | |
| `index_select` | have | high | the index is an `int[]` |
| `masked_fill` | missing | high | |
| `masked_select`, `nonzero` | missing | medium | |
| `where` | missing | high | |
| `tril`, `triu` | missing | high | |
| `roll`, `flip` | missing | high | |
| `movedim`, `swapaxes` | missing | medium | |
| `diag`, `diagonal` | missing | medium | |
| `take`, `take_along_dim` | missing | low | |
| `unfold`, `as_strided` | missing | low | |
| Views that share numbers with their source | partial | medium | reshape, flatten, squeeze, unsqueeze, detach share; the others copy |

### Indexing and slicing

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `x[i]` (one entry, the axis goes) | missing | high | `indexSelect` keeps the axis |
| `x[a:b]`, `x[:, a:b]` | partial | high | `slice(dim, start, end)`: one axis per call, no step, no negative places |
| `x[a:b:step]` | missing | high | |
| `x[..., i]`, `x[None]` | missing | medium | |
| `x[index_tensor]`, `x[rows, cols]` | partial | high | one axis with `indexSelect` |
| `x[mask]` | missing | medium | |
| `x[...] = value` (assignment) | missing | high | |

### Broadcasting

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| In `+ - * /` | have | high | |
| In `matmul` (the axes in front) | have | high | |
| In comparisons, `where`, `masked_fill`, `pow`, `maximum`, `lerp` and the rest | missing | high | the operations themselves are missing |
| `torch.broadcast_tensors`, `broadcast_shapes` | missing | low | `Shape.broadcast` gives the shape |

### Number-by-number math

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `add`, `sub`, `mul`, `div`, `neg` | have | high | tensor or plain number |
| `pow(number)` | have | high | |
| `pow(tensor)`, `number ** tensor` | missing | high | |
| `exp`, `log`, `sqrt`, `abs`, `tanh`, `sigmoid`, `relu`, `silu` | have | high | |
| `log2`, `log10`, `log1p`, `expm1`, `exp2` | missing | high | |
| `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `asinh`, `acosh`, `atanh` | missing | high | |
| `atan2`, `hypot` | missing | medium | |
| `rsqrt`, `reciprocal`, `square` | missing | high | |
| `floor`, `ceil`, `round`, `trunc`, `frac` | missing | high | |
| `sign`, `sgn` | missing | high | |
| `clamp`, `clip` | missing | high | |
| `maximum`, `minimum`, `fmax`, `fmin` | missing | high | |
| `lerp` | missing | high | |
| `fmod`, `remainder`, `floor_divide` | missing | medium | |
| `erf`, `erfc`, `erfinv`, `lgamma`, `digamma` | missing | medium | `erf` is what an exact GELU needs |
| `eq`, `ne`, `lt`, `le`, `gt`, `ge` | missing | high | |
| `logical_and`, `logical_or`, `logical_not`, `logical_xor` | missing | high | |
| `isnan`, `isinf`, `isfinite`, `nan_to_num` | missing | high | |
| `torch.equal`, `allclose`, `isclose` | missing | high | |
| Bit operations (`bitwise_and`, shifts) | missing | low | |
| `softmax`, `log_softmax` | have | high | |

### Reductions

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `sum()`, `sum(dim, keepdim)` | have | high | one axis per call |
| `sum(dims)` over several axes | missing | high | |
| `mean()`, `mean(dim, keepdim)` | have | high | one axis per call |
| `var`, `std` with `correction` | missing | high | |
| `max()`, `max(dim)` | partial | high | values only |
| `max(dim)` with the places, `min()`, `min(dim)` | missing | high | |
| `amax`, `amin` | missing | medium | |
| `argmax` | partial | high | gives `int` or `int[]`; no keepdim |
| `argmin` | missing | high | |
| `prod` | missing | high | |
| `cumsum` | missing | high | |
| `cumprod`, `cummax`, `cummin` | missing | medium | |
| `logsumexp` | missing | high | |
| `norm`, `linalg.vector_norm` | missing | high | |
| `all`, `any` | missing | high | |
| `topk` | missing | high | |
| `sort`, `argsort` | missing | high | |
| `median`, `quantile`, `mode`, `kthvalue` | missing | low | |
| `count_nonzero`, `unique`, `bincount`, `histc` | missing | low | |

### Matrix products

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `matmul` with broadcasting, one-axis sides | have | high | the fast paths (vector module, threads) are here |
| `mm`, `bmm` | missing | high | `matmul` does the work; the strict shapes are missing |
| `mv`, `dot`, `outer` | missing | high | |
| `einsum` | missing | high | |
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
| `torch.enable_grad()`, `set_grad_enabled`, `is_grad_enabled` | missing | high | |
| `detach()` | have | high | |
| `retain_graph` | partial | medium | the graph is always kept; a second `backward()` is allowed |
| `torch.autograd.grad` | partial | high | `Autograd.grad(output, inputs...)`, with `grad_outputs` and `allow_unused`; no `create_graph`; one output |
| `tensor.register_hook` | missing | high | |
| `retain_grad()`, `is_leaf`, `grad_fn` | missing | high | |
| `torch.autograd.gradcheck` | have | high | `Autograd.gradcheck(f, inputs...)`: full Jacobian against central differences in FLOAT64, PyTorch's defaults |
| `create_graph` (gradients of gradients) | missing | low | a pass-back function works on arrays, not on tensors |
| `torch.autograd.Function` (your own operation) | have | medium | `Tensor.result(data, shape, parents, passBack)`; for any kind `Tensor.result(values, dtype, shape, parents, wideBack)` |
| `torch.autograd.functional.jacobian`, `hessian`, `vjp`, `jvp` | missing | low | |
| Forward mode, `torch.func` | missing | low | |
| Anomaly detection | missing | low | |

### In-place operations

| PyTorch | Status | Priority | Notes |
|---|---|---|---|
| `add_`, `sub_`, `mul_`, `div_`, `clamp_`, `fill_`, `zero_`, `copy_` and the rest | missing | high | |
| Version counter: a changed tensor that a gradient still needs is refused | missing | high | |
| In-place on a leaf that requires a gradient is refused | missing | high | |

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
