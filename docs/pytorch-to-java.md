# PyTorch name, Java name

Names follow PyTorch's, in Java's spelling: `log_softmax` is `logSoftmax`, `zero_grad` is `zeroGrad`. Java has no
operators for classes and no named arguments, so `a + b` is `a.add(b)` and options are given in a fixed order.

| PyTorch | Here | Notes |
|---|---|---|
| `torch.tensor([[1., 2.], [3., 4.]])` | `Torch.tensor(new float[][] {{1, 2}, {3, 4}})` | one number, shape (): `Torch.scalar(2.5)` (`Torch.tensor(5f)` has shape (1), not ()); one axis: `Torch.tensor(1f, 2.5f, 3f)`; any shape: `Torch.tensor(new float[] {0, 1, 1, 0}, 4, 1)`. A decimal number given to `Torch.tensor` needs an `f` |
| `torch.tensor(data, dtype=torch.float64)`, `torch.int64`, `torch.bool` | `Torch.tensor(double[] data, shape...)`, `Torch.tensor(long[] data, shape...)`, `Torch.tensor(boolean[] data, shape...)` | the Java array says the kind; without a shape the tensor has one axis; one number: `Torch.scalar(5, DType.INT64)` |
| `x.dtype`, `x.to(torch.float64)`, `x.double()`, `x.long()` | `x.dtype()`, `x.to(DType.FLOAT64)`, `x.to(DType.INT64)` | kinds: `DType.FLOAT32` (the default), `FLOAT64`, `INT64`, `BOOL`; mixed kinds follow PyTorch's promotion |
| `x.tolist()`, `x.numpy()` | `x.toDoubleArray()`, `x.toFloatArray()`, `x.toLongArray()`, `x.toIntArray()`, `x.toBooleanArray()` | copies, row after row |
| `torch.zeros(2, 3)`, `ones`, `randn`, `rand` | `Torch.zeros(2, 3)`, ... | |
| `torch.arange(5)`, `torch.randperm(5)` | `Torch.arange(5)`, `Torch.randperm(5)` | `randperm` gives an `int[]` |
| `torch.full((2, 3), 5.0)` | `Torch.full(new int[] {2, 3}, 5.0)` | the shape, then the value |
| `torch.manual_seed(0)` | `Torch.manualSeed(0)` | same seed, same numbers on every run; not PyTorch's numbers |
| `with torch.no_grad():` | `try (var off = Torch.noGrad()) { ... }` | for testing a model or changing weights by hand: nothing inside is remembered for gradients. Java's "try with a resource": gradients come back on at the closing `}`; `off` is not used inside |
| `a + b`, `a - b`, `a * b`, `a / b`, `-a`, `a ** 2` | `a.add(b)`, `a.sub(b)`, `a.mul(b)`, `a.div(b)`, `a.neg()`, `a.pow(2)` | Java has no operators for classes; `b` can be a tensor or a number |
| `a @ b` | `a.matmul(b)` | |
| `x.exp()`, `log`, `sqrt`, `abs`, `relu`, `tanh`, `sigmoid` | the same | |
| `x.softmax(dim)`, `x.log_softmax(dim)` | `x.softmax(dim)`, `x.logSoftmax(dim)` | |
| `x.sum()`, `x.sum(dim)`, `x.sum(dim, keepdim=True)`, `mean`, `max` | `x.sum()`, `x.sum(dim)`, `x.sum(dim, true)`, ... | `x.max(dim)` gives the values only; the places come from `x.argmax(dim)` |
| `x.argmax(dim)`, `x.argmax()` | `x.argmax(dim)`, `x.argmax()` | `argmax(dim)` gives an `int[]`, not a tensor: for scores of shape (32, 10), `argmax(-1)` is 32 numbers, the best class of each row. `argmax()` gives one `int`, the place of the biggest number counting row after row |
| `x.reshape(...)`, `flatten`, `unsqueeze`, `squeeze`, `transpose`, `t`, `permute` | the same | `x.view` is not there: use `reshape`. `x.T` is not there: use `t()` for two axes, `permute` for more |
| `x[:, 1:3]` | `x.slice(1, 1, 3)` | the axis (counted from 0; -1 is the last), the start (included), the end (not included); for two axes, call `slice` twice |
| `x[rows]`, `x.index_select(dim, index)` | `x.indexSelect(dim, index)` | `index` is an `int[]` of places from 0 up; for `x[rows]` the axis is 0. Picking one entry keeps the axis, with size 1: unlike Python's `x[0]`, so add `.squeeze(0)` to drop it |
| `torch.cat(tensors, dim)`, `torch.stack` | `Torch.cat(list, dim)`, `Torch.stack` | |
| `x.shape`, `x.size(dim)`, `x.dim()`, `x.numel()`, `x.item()` | `x.shape()`, `x.size(dim)`, `x.dim()`, `x.numel()`, `x.item()` | `x.shape()` is a `Shape`, not a list: one size is `x.size(dim)`, all of them `x.shape().sizes()` |
| (no twin) | `x.data()` | the tensor's own `float[]`, not a copy and not PyTorch's `x.data`: read it, do not write to it |
| `x.requires_grad_(True)`, `x.grad`, `x.detach()` | `x.requiresGrad(true)`, `x.grad()`, `x.detach()` | `requiresGrad(true)` changes `x` itself and returns it |
| `loss.backward()` | `loss.backward()` | |
| `torch.sin(x)`, `x.clamp(0, 1)`, `x > 0`, `torch.where(c, a, b)`, `x.masked_fill(m, v)` | `x.sin()`, `x.clamp(0, 1)`, `x.gt(0)`, `Torch.where(c, a, b)`, `x.maskedFill(m, v)` | comparisons give BOOL tensors; `2.0 ** x` is `Torch.pow(2.0, x)` |
| `x[1]`, `x[:, 1::2]`, `x[mask]`, `x.split(2, 1)` | `x.select(0, 1)`, `x.slice(1, 1, Integer.MAX_VALUE, 2)`, `x.maskedSelect(mask)`, `x.split(2, 1)` | one axis per call; `split`, `chunk` and `unbind` give a `List<Tensor>` |
| `x.sum((0, 2))`, `x.var(1, correction=0)`, `values, idx = x.max(1)`, `x.topk(3)` | `x.sum(new int[] {0, 2}, false)`, `x.var(new int[] {1}, 0, false)`, `x.maxWithIndices(1, false)`, `x.topk(3)` | `ValuesIndices` has `values()` and `indices()` |
| `torch.arange(0, 1, 0.1)`, `torch.linspace(0, 1, 5)`, `torch.eye(3)`, `torch.zeros_like(x)`, `torch.randint(0, 10, (2, 3))` | `Torch.arange(0, 1, 0.1)`, `Torch.linspace(0, 1, 5)`, `Torch.eye(3)`, `Torch.zerosLike(x)`, `Torch.randint(0, 10, 2, 3)` | `g = torch.Generator().manual_seed(42)` is `new Generator().manualSeed(42)`, given first: `Torch.randn(g, 2, 3)` |
| `torch.einsum("bij,bjk->bik", a, b)`, `torch.bmm(a, b)`, `a.dot(b)` | `Torch.einsum("bij,bjk->bik", a, b)`, `a.bmm(b)`, `a.dot(b)` | |
| `h = y.register_hook(lambda g: g * 2)`, `y.retain_grad()`, `with torch.enable_grad():` | `RemovableHandle h = y.registerHook(g -> g.mul(2.0))`, `y.retainGrad()`, `try (var on = Torch.enableGrad()) { ... }` | a hook may return null to keep the gradient |
| `x.add_(1)`, `x.clamp_(0, 1)`, `x.zero_()`, `x.copy_(y)`, `x._version` | the same names: `x.add_(1)`, ..., `x.version()` | |
| `x[:, 1:3] = v`, `x[:, 0] = 5`, `x[mask] = 0`, `x.index_add_(0, idx, src)` | `x = x.sliceScatter(v, 1, 1, 3, 1)`, `x = x.selectScatter(Torch.scalar(5f), 1, 0)`, `x.maskedFill_(mask, 0)`, `x.indexAdd_(0, idx, src)` | slices here are copies, so an assignment is a function that gives the new tensor |
| `torch.autograd.grad(loss, [x, w])` | `Autograd.grad(loss, x, w)` | new tensors; nobody's `.grad` changes |
| `torch.autograd.gradcheck(f, inputs)` | `Autograd.gradcheck(f, inputs...)` | `f` takes a `Tensor[]`; the inputs are FLOAT64 |
| `torch.nn.Module`, `Parameter`, `Sequential` | `Module`, `Parameter`, `Sequential` | |
| `Linear`, `Embedding`, `LayerNorm`, `Dropout`, `ReLU`, `Tanh`, `Sigmoid`, `Flatten` | the same | as in PyTorch, the `Flatten` layer keeps the batch axis (`x.flatten(1)`), while `x.flatten()` makes one axis of everything |
| `Conv2d(1, 8, 3, padding=1, bias=False)` | `new Conv2d(1, 8, 3, 1, 1, false)` | in, out, kernel, stride, padding, bias: Java has no named arguments |
| `MaxPool2d(2)`, `BatchNorm2d(8)` | `new MaxPool2d(2)`, `new BatchNorm2d(8)` | as in PyTorch, the stride of `MaxPool2d` is its kernel size unless given: `new MaxPool2d(kernel, stride, padding)`; `new BatchNorm2d(channels, eps, momentum)` |
| `CrossEntropyLoss`, `MSELoss` | the same | `CrossEntropyLoss` takes raw scores of shape (rows, classes) or (rows, classes, d1, ...), before any softmax, and the right classes as an `int[]`; `new CrossEntropyLoss(ignoreIndex)` sets the class number that marks rows to leave out (-100 by default); `new CrossEntropyLoss(weight, ignoreIndex, reduction, labelSmoothing)` has the other options. `MSELoss` takes two tensors of one shape |
| `torch.nn.functional` | `Functional` | |
| `model.parameters()`, `named_parameters()`, `state_dict()`, `load_state_dict()`, `train()`, `eval()` | `parameters()`, `namedParameters()`, `stateDict()`, `loadStateDict()`, `train()`, `eval()` | the names in the state are PyTorch's |
| `torch.nn.utils.clip_grad_norm_` | `Utils.clipGradNorm` | |
| `torch.optim.SGD`, `Adam`, `AdamW`, `lr_scheduler.StepLR` | `SGD`, `Adam`, `AdamW`, `StepLR` | `SGD(parameters, lr, momentum, weightDecay)`: no dampening in between; all of PyTorch's settings in PyTorch's order: `SGD(parameters, lr, momentum, dampening, weightDecay, nesterov)`. `Adam(parameters, lr, beta1, beta2, eps, weightDecay)`: the two betas are separate numbers; a last `true` turns amsgrad on. Shorter forms exist: `new SGD(parameters, lr)`, `new Adam(parameters, lr)`. `new StepLR(optimizer, stepSize, gamma)`, then `schedule.step()` once per epoch |
| `torch.optim.RMSprop`, `Adagrad`, `Adadelta`, `Adamax`, `NAdam`, `RAdam` | the same | `new RMSprop(parameters, lr)` with PyTorch's other defaults, or every setting in PyTorch's order: `RMSprop(parameters, lr, alpha, eps, weightDecay, momentum, centered)`, `Adagrad(parameters, lr, lrDecay, weightDecay, initialAccumulatorValue, eps)`, `Adadelta(parameters, lr, rho, eps, weightDecay)`, `Adamax(parameters, lr, beta1, beta2, eps, weightDecay)`, `NAdam(parameters, lr, beta1, beta2, eps, weightDecay, momentumDecay, decoupledWeightDecay)`, `RAdam(parameters, lr, beta1, beta2, eps, weightDecay, decoupledWeightDecay)` |
| `lr_scheduler.MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `CosineAnnealingWarmRestarts`, `LinearLR`, `ConstantLR`, `PolynomialLR`, `LambdaLR`, `MultiplicativeLR`, `OneCycleLR`, `ReduceLROnPlateau`, `SequentialLR`, `ChainedScheduler` | the same; all extend `LRScheduler` | settings in PyTorch's order: `new MultiStepLR(optimizer, new int[] {30, 80}, 0.1)`, `new CosineAnnealingLR(optimizer, tMax, etaMin)`, `new LinearLR(optimizer, startFactor, endFactor, totalIters)`, `new LambdaLR(optimizer, epoch -> 0.95 * epoch)`, `new OneCycleLR(optimizer, maxLr, totalSteps)`, `new ReduceLROnPlateau(optimizer, "min", factor, patience)` with `schedule.step(validationLoss)`, `new SequentialLR(optimizer, List.of(warmup, main), new int[] {5})`. `scheduler.get_last_lr()` is `getLastLr()`, a `double[]` with one rate per group |
| `optimizer.param_groups[0]["lr"] = 0.01`, `add_param_group({"params": ..., "lr": 0.1})` | `optimizer.paramGroups().get(0).setLr(0.01)`, `optimizer.addParamGroup(parameters, Map.of("lr", 0.1))` | a group's other settings by PyTorch's names: `group.get("momentum")`, `group.set("weight_decay", 0.1)`, `group.set("nesterov", true)`; `betas` is `"beta1"` and `"beta2"` |
| `optimizer.state_dict()`, `load_state_dict()`, `zero_grad(set_to_none=False)` | `optimizer.stateDict()`, `loadStateDict()`, `zeroGrad(false)` | the state is plain maps and lists holding tensors and numbers |
| `TensorDataset`, `DataLoader` | the same | `new DataLoader(new TensorDataset(x, y), batchSize, shuffle)`, then `for (Tensor[] batch : loader)`: `batch[0]` is a batch of `x`, `batch[1]` of `y`. Class numbers for `CrossEntropyLoss` must be an `int[]`, so `Digits.java` cuts its batches by hand |
| `DataLoader(ds, batch_size=32, shuffle=True, drop_last=True, generator=g)` | `DataLoader.builder(ds).batchSize(32).shuffle(true).dropLast(true).generator(g).build()` | also `sampler`, `batchSampler`, `collate`; the same order as PyTorch for the same seed |
| `torch.Generator().manual_seed(0)`, `random_split(ds, [0.8, 0.2], g)` | `new Generator(0)`, `Datasets.randomSplit(ds, new double[] {0.8, 0.2}, g)` | `Subset`, `ConcatDataset`, `RandomSampler`, `WeightedRandomSampler`, ... as in PyTorch |
| `torch.save({"model": ..., "optimizer": ..., "epoch": 5}, path)`, `torch.load(path)` | `Checkpoint.save(map, path)`, `Checkpoint.load(path)` | a safetensors file, not pickle; `tools/checkpoint.py` reads and writes it in Python |
| `safetensors.torch.save_file(model.state_dict(), path)` | `Safetensors.save(model.stateDict(), path)` | the safetensors format, not the pickle format of `torch.save`; in Python, read it with `safetensors.torch.load_file` |

What is not in this table is probably not in the library: see [what is left out](differences.md).

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
