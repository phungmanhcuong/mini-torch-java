# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Number types (`DType`): 64-bit floats, whole numbers (`INT64`) and true/false next to 32-bit floats, with
  PyTorch's promotion rules, `x.to(dtype)`, and every existing operation and gradient on them. FLOAT32 tensors
  keep their fast loops; the other kinds run plain 64-bit loops (`Wide`). `Autograd.grad` and `Autograd.gradcheck`
  (central differences in 64 bits). 171 new cases recorded from PyTorch 2.15 (`tools/record_tensor_fixtures.py`).
  What PyTorch has and what is here, row by row: [docs/pytorch-parity.md](docs/pytorch-parity.md).
- Math number by number on every kind, with gradients: `log2`, `log10`, `log1p`, `expm1`, `exp2`, the trigonometric
  and hyperbolic functions, `rsqrt`, `reciprocal`, `square`, `erf`, `erfc`, `floor`, `ceil`, `round`, `trunc`,
  `frac`, `sign`, `nanToNum`, `clamp`, `pow(tensor)`, `maximum`, `minimum`, `atan2`, `hypot`, `fmod`,
  `remainder`, `floorDivide`, `lerp`; comparisons and logic (`eq` ... `ge`, `logicalAnd` ..., `isnan`, `isclose`,
  `allclose`, `equal`); `Torch.where` and `maskedFill`. 213 new cases recorded from PyTorch 2.15 (`math.json`).
- Moving, repeating, picking and placing numbers on every kind (`ShapeOps`): `view`, `expand`, `expandAs`,
  `broadcastTo`, `repeat`, `tile`, `repeatInterleave`, `flatten(start, end)`, `unflatten`, `movedim`, `swapaxes`,
  `flip`, `roll`, `slice(dim, start, end, step)` with Python's rules, `narrow`, `select` (`x[i]`), `split`, `chunk`,
  `unbind`, `indexSelect` with an INT64 tensor, `gather`, `scatter`, `scatterAdd`, `maskedSelect`, `nonzero`,
  `tril`, `triu`, `diagonal`, `diag`. 109 new cases recorded from PyTorch 2.15 (`shape.json`).
- Reductions (`Reductions`): `sum` and `mean` over several axes, `var` and `std` with `correction`, `prod`,
  `logsumexp`, `norm` (any p, infinity, 0), `all`, `any`, `countNonzero`, `amax`, `amin`, `min`, `maxWithIndices`,
  `minWithIndices` (a `ValuesIndices`), `argmax(dim, keepDim)`, `argmin`, `cumsum`, `cumprod`, `sort`, `argsort`,
  `topk`. 109 new cases recorded from PyTorch 2.15 (`reductions.json`).
- Making tensors (`Creation`): `zeros`, `ones`, `full` of any kind; `arange(start, end, step)`, `linspace`,
  `logspace`, `eye`; `zerosLike`, `onesLike`, `fullLike`, `randLike`, `randnLike`; `x.clone()`; random numbers of
  FLOAT64, `randint`, `normal`, `bernoulli`, `multinomial`, and `Generator` objects of one's own
  (`new Generator().manualSeed(42)`). 26 new cases recorded from PyTorch 2.15 (`creation.json`).
- Matrix products (`Products`): `mm`, `bmm`, `mv`, `dot`, `outer`, `trace`, and `Torch.einsum` (any number of
  inputs, diagonals, implicit output, `...`); each pair of inputs runs through the fast `matmul`. 55 new cases
  recorded from PyTorch 2.15 (`products.json`).
- Autograd: `x.registerHook(g -> ...)` (a `RemovableHandle`), `x.retainGrad()`, `x.isLeaf()`,
  `Torch.enableGrad()`, `Torch.setGradEnabled(on)` (a `GradMode`), `Torch.isGradEnabled()`, as in PyTorch.
- In-place operations (`InPlace`): `add_`, `sub_`, `mul_`, `div_`, `pow_`, `neg_`, `abs_`, `exp_`, `log_`,
  `sqrt_`, `relu_`, `sigmoid_`, `tanh_`, `clamp_`, `maskedFill_`, `fill_`, `zero_`, `copy_`, with PyTorch's
  refusals (a leaf that wants a gradient, a result kind that does not fit) and a version counter (`x.version()`):
  `backward()` refuses a step whose numbers were changed in place. 50 new cases recorded from PyTorch 2.15
  (`inplace.json`).
- Python's `x[...] = v` as PyTorch's functions (`Placing`): `sliceScatter`, `selectScatter`, `indexCopy`,
  `indexAdd`, `indexFill`, and `indexCopy_`, `indexAdd_`, `indexFill_`. 17 new cases recorded from PyTorch 2.15
  (`assign.json`).

### Changed
- Adam and AdamW update the weights in 32-bit floats, with the JDK's vector API when it is there (as PyTorch does
  for float32 weights). One step over 8 million weights: 96.7 ms before, 14.6 ms after on one ARM core. A SmolLM2
  training step (8 threads): 2.03 s before, 1.88 s after (median of 3 turns each). The results match PyTorch's
  within the same tests as before; the last digits of the SmolLM2 losses move by at most 4e-6.
- `silu` and its gradient run in 32-bit floats with the vector API when it is there, using the same e^x as softmax
  (`VectorRows`). The last few numbers of a piece go through the same vector steps under a mask, so the result does
  not depend on the number of threads. silu over 1,572,864 numbers on one ARM core: 77.6 ms before, 9.5 ms after
  (forward); 136 ms before, 19.6 ms after (forward and backward); middle of 5 turns each. The machine was busy
  (load 25-36 on 8 cores) during these runs, so the times are slower than on a quiet machine; the gap between the two
  is far larger than the swing between turns. silu is about 2% of a SmolLM2 training step, so a step gains at most
  about that much; this was not measured.
- SmolLM2's feed-forward gate, silu(gate) * up, runs in one pass forward and one pass backward (`SwiGlu`, inside the
  example; no new public operation). The numbers are those of `gate.silu().mul(up)`, bit for bit, with and without
  the vector module. The vector sigmoid now multiplies by 1 / (1 + e) instead of dividing, so the gradient takes one
  division. Over 1,572,864 numbers, forward and backward, main against this change in 5 turns each: one core 40.1 ms
  before, 31.5 ms after (faster in all 5 turns, 1.04x to 1.44x); 8 threads 31.8 ms before, 25.9 ms after (1.13x to
  2.30x). Forward alone showed no gain on one core. The machine was busy (load 26-36 on 8 cores), so the size of the
  gain is rough; the gate is a few percent of a training step, which was not timed.

## [0.3.1] - 2026-12-08

### Changed
- `run.sh` and the benchmark start Java with two switches that make matrix products about 10% faster on ARM:
  `-XX:ObjectAlignmentInBytes=16` (a vector never lies across two cache lines) and `-XX:LoopUnrollLimit=400` (the
  compiler may unroll the product's inner loop). The benchmark page lists these and the ideas that were measured
  and did not help ("What Java itself offers"), with new results: faster than PyTorch in 13 of 19 comparisons.

## [0.3.0] - 2026-12-08

Speed. The same results (every test passes unchanged), several times faster: the benchmark page has the numbers
against PyTorch and against version 0.2.0.

### Changed
- The matrix product works on blocks of 4 rows by 6 vectors, from packed copies of both tables that the inner loop
  reads from place 0, so Java leaves the bounds checks out of it. A transposed table is read in place ("turned"),
  never copied.
- `Linear` and `Conv2d` are one operation each (they were a chain of four): no transposed copy of the weights, the
  bias added in place, a convolution's windows copied as runs, one matrix product per image.
- Every operation on single numbers (add, mul, exp, ...) has its own loop, which Java compiles to vector
  instructions. Softmax, cross-entropy and the norms use vector loops with their own e^x
  ([`VectorRows`](src/main/java/minitorch/VectorRows.java)).
- The worker threads stay awake for a fraction of a millisecond after a loop, so the next loop starts at once
  ([`Threads`](src/main/java/minitorch/Threads.java)). `Adam` and gradient clipping use all threads.
- A weight keeps the gradient array it is handed instead of a copy of it.
- The benchmark holds the 1-thread runs of every engine to one core (`taskset`): PyTorch's `Linear` and `Conv2d`
  use several cores otherwise, whatever `torch.set_num_threads` says.

### Added
- `Matrix` (a table read inside an array, also transposed, without copying) and `Rows` (sums over one row) are
  public, for code that builds its own operations with `Tensor.result`.

## [0.2.0] - 2026-12-08

A real language model runs on the library, the speed is measured against PyTorch, and the documents are split into
guides.

### Added
- Example 4, [SmolLM2-135M](docs/smollm2.md): the model built from the library's own operations. It gives the same
  scores and writes the same tokens as small-llm-json-cpu's engine and as PyTorch; `SmolLmCheck` compares the three.
- `Tensor.silu()`, `SiLU`, `RMSNorm`, `Functional.layerNorm` and `Functional.rmsNorm`.
- Weight files with 16-bit numbers (`F16` and `BF16`) are read.
- A [benchmark](docs/benchmarks.md) against PyTorch and against the engine this library started from
  (`benchmarks/run.sh`), with the results of an 8-core ARM server.
- Guides in `docs/`, `CONTRIBUTING.md`, `SECURITY.md`, `NOTICE`, and a check of the documents in CI
  (`tools/check_docs.py`).

### Changed
- Softmax, log-softmax, cross-entropy, LayerNorm and RMSNorm work one row at a time on all cores. The benchmark
  page shows the times before and after.
- The expected values in `expected/` are recorded with PyTorch 2.15.0 on Linux (they were recorded with 2.10.0 on
  macOS). The tests pass against both sets.

## [0.1.0] - 2026-12-08

The first version: tensors with gradients and about 35 operations; `Module` and the layers `Linear`, `Embedding`,
`LayerNorm`, `Dropout`, `Conv2d`, `MaxPool2d`, `BatchNorm2d`, `Sequential`; cross-entropy and MSE losses; `SGD`,
`Adam`, `AdamW`, `StepLR`, gradient clipping; `TensorDataset` and `DataLoader`; safetensors weight files; three
examples. Every result is checked against values recorded from PyTorch. Eight review rounds went into it: wrong
results on plain inputs first, then edge cases (one number as a tensor, NaN and infinite gradients, empty shapes,
wrong weight files).
