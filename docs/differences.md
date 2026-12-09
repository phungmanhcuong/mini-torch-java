# What is different from PyTorch

Everything the library does support gives PyTorch's results. This page lists what it does not have, and the places
where it behaves differently on purpose.

## Left out

- Only the CPU. Four kinds of number: 32-bit floats (the default), 64-bit floats, whole numbers (`INT64`) and
  true/false; no 8-, 16- or 32-bit whole numbers, no 16-bit floats, no complex numbers. The layers, the optimizers
  and the weight files work on 32-bit floats, and the layers take class numbers and token ids as an `int[]`.
- In-place operations (`x.add_(y)`, `x.clamp_(0, 1)`, `x.copy_(src)`, ...) are there for the common ones, with
  PyTorch's version check: a tensor that a backward step still needs and that was changed in place is refused at
  `backward()`. The check is stricter than PyTorch's in one case: an in-place change of a result of an ordinary
  operation (`y = a.mul(2); y.add_(1)`) is refused at `backward()`, because here every operation may read its own
  result; change a `clone()` instead, or a tensor made in place. Training's own machinery (optimizers, gradient
  clipping, `Init`, `loadStateDict`, BatchNorm's running numbers) writes into `data()` and does not count as a change.
- Gradients of gradients: no (`create_graph`). Tensor hooks: yes, `x.registerHook(g -> ...)`.
- Every `backward()` adds to the gradients that are there, as in PyTorch, which is why a training loop calls
  `optimizer.zeroGrad()` each step. Unlike PyTorch, a second `backward()` through the same calculation is allowed;
  PyTorch refuses it unless you ask it to keep the graph.
- Convolutions and pooling need a batch axis: (batch, channels, ...); PyTorch also takes one unbatched input.
- Optimizers: no `step(closure)`, and none of PyTorch's speed switches (`foreach`, `fused`, `capturable`,
  `differentiable`). In a group's settings and in `stateDict()`, PyTorch's pair `betas` is two numbers, `beta1` and
  `beta2`; the `state` part of `stateDict()` is a list with one map per weight (PyTorch: a dict by position).
- Learning-rate schedules: no `step(epoch)` and no `last_epoch` argument (resume with `loadStateDict`); a
  schedule's `stateDict()` holds its counters and rates, not its own settings; `ReduceLROnPlateau` takes one lowest
  rate for all groups; `OneCycleLR` takes the number of steps, not epochs and steps per epoch. No `CyclicLR`.
- A layer needs at least one channel: `Conv2d` and `BatchNorm2d` refuse 0.
- Starting weights use Java's random numbers. A seed gives the same weights on every run, but not the weights
  PyTorch makes from that seed. To start from the same weights, load them from a file.
- Hundreds of other PyTorch operations.

## Different on purpose

| Where | PyTorch | Here | Why |
|---|---|---|---|
| A second `backward()` on the same result | refused unless `retain_graph=True` | allowed; the gradients add up | simpler, and nothing is freed behind your back |
| An optimizer given the same weight twice | a warning | refused | the weight would be moved twice per step |
| A group added to the optimizer after a schedule was made | works for some schedules, fails for others | refused at the schedule's next step | the schedule has no starting rate for it |
| `OneCycleLR` stepped past its last step | `ValueError` | `IllegalStateException` | the same refusal, Java's name |
| `Conv2d` or `BatchNorm2d` with 0 channels | fails when used | refused when made | the mistake shows up where it was made |
| `x.squeeze()` and `x.t()` with nothing to change | a new view object | the same tensor | numbers and gradients are the same |
| `x.max(dim)`, `x.min(dim)` | values and places | values; both from `x.maxWithIndices(dim, keepDim)` (a `ValuesIndices`) | Java has no tuples, and `max(dim)` already gave the values |
| Class numbers and token ids | a tensor of whole numbers | an `int[]` in the layers | `x.toIntArray()` turns an INT64 tensor into one |
| An INT64 tensor | exact up to 2^63, wraps around beyond | exact up to 2^53, no wrap-around | every kind but FLOAT32 is kept as 64-bit floats; one set of plain loops serves them all |
| `x.float()`, `x.double()`, `x.long()` | methods | `x.to(DType.FLOAT32)`, ... | `float`, `double` and `long` are Java keywords |
| `x + 2` and `x + 2.0` on whole numbers | INT64 and float32 | the same, by the Java type: `x.add(2)` and `x.add(2.0)` | Java tells an `int` from a `double` the way Python does |
| `x.data()` on a tensor that is not FLOAT32 | (no twin) | refused; `toDoubleArray()`, `toLongArray()`, `toBooleanArray()` give copies | `data()` is the tensor's own `float[]` |
| `torch.sin`, `clamp`, `where` and the other operations of `MathOps` on FLOAT32 | float32 loops | 64-bit loops, the result rounded to 32 bits | one loop for every kind; the result is as close or closer, a little slower |
| `expand`, `slice`, `select`, `narrow`, `split`, `diagonal` | views that share the numbers | copies | an in-place change of one does not reach its source; only `reshape`/`view`/`flatten`/`squeeze`/`unsqueeze`/`detach` share |
| `torch.arange(2, 9, 3)` (whole numbers) | INT64 | `Torch.arange(2, 9, 3)` is FLOAT32; INT64 with `Torch.arange(2, 9, 3, DType.INT64)` | Java passes the numbers as `double`; `Torch.arange(end)` was FLOAT32 already |
| `y.exp_()` and then `y.mul_(2)` | refused at backward (exp_ keeps its result) | allowed and exact | here an in-place result keeps a copy of its own numbers |
| `x[:, 1:3] = v` | assignment through a view | `x = x.sliceScatter(v, 1, 1, 3, 1)` (PyTorch's `torch.slice_scatter`), `selectScatter`, `indexCopy_` | Java has no index operator, and slices are copies here |
| `torch.save` | pickle | safetensors | reading a file must never run code |
| Random numbers | PyTorch's generator | Java's | the same seed gives the same numbers on every run, but not PyTorch's |
| A softmax share smaller than about e^-87 | a tiny number, down to e^-103 | 0 | the fast e^x works with normal 32-bit numbers only; the gap is below 0.00000000000000000000000000000000000001 |

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
