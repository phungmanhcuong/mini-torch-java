# What is different from PyTorch

Everything the library does support gives PyTorch's results. This page lists what it does not have, and the places
where it behaves differently on purpose.

## Left out

- Only the CPU, only 32-bit floating-point numbers, also for `Torch.arange`. There is no tensor of whole numbers:
  class numbers are an `int[]`, token ids an `int[]` or a tensor holding whole numbers.
- No operation on tensors changes a tensor's numbers in place (`x.add_(1)` has no twin here). Numbers that exist are changed
  only by training's own machinery: optimizers, gradient clipping, `backward()` and `zeroGrad()` (gradients), the
  weight-filling helpers of `Init`, `loadStateDict`, and BatchNorm's running numbers.
- Gradients of gradients and hooks: no.
- Every `backward()` adds to the gradients that are there, as in PyTorch, which is why a training loop calls
  `optimizer.zeroGrad()` each step. Unlike PyTorch, a second `backward()` through the same calculation is allowed;
  PyTorch refuses it unless you ask it to keep the graph.
- `Conv2d`: no dilation or groups. `MaxPool2d`: square kernels, no ceil mode. `LayerNorm`: over the last axis only.
- Losses give the mean (no `reduction="sum"` or `"none"`).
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
| `x.max(dim)` | values and places | values; places from `x.argmax(dim)` | Java has no tuples |
| Class numbers and token ids | a tensor of whole numbers | an `int[]` | there is one number type, 32-bit floats |
| `torch.save` | pickle | safetensors | reading a file must never run code |
| Random numbers | PyTorch's generator | Java's | the same seed gives the same numbers on every run, but not PyTorch's |
| A softmax share smaller than about e^-87 | a tiny number, down to e^-103 | 0 | the fast e^x works with normal 32-bit numbers only; the gap is below 0.00000000000000000000000000000000000001 |

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
