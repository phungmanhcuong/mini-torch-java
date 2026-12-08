# Benchmarks

How fast is it? Since version 0.3.0, faster than PyTorch on a CPU for most of the work measured here, and slower
for large matrix products, which PyTorch hands to a hand-tuned math library. This page has the numbers,
what was done to get them, and where the limit is.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.svg">
    <img alt="Bar chart: time of mini-torch-java relative to PyTorch for each piece of work, at 1 and 8 threads" src="assets/benchmark-light.svg">
  </picture>
</p>

<p align="center"><em>How many times the time of PyTorch each piece of work takes (log scale; left of the line is
faster than PyTorch). The numbers are in the tables below.</em></p>

## What is measured

Three programs do the same work with the same shapes:

- **mini-torch-java**, started with Java's vector module;
- **PyTorch** (the CPU build), as the original it is modelled on;
- **small-llm-json-cpu (Java)**, the engine mini-torch-java started from, on the work both have. It shows whether
  making the engine general made it slower.

Each piece of work runs for 3 seconds to warm up, then 5 runs of at least 1 second each; a run's number is its
seconds per pass. One program runs at a time. "Forward and backward" means: run the layer, add up the result, call
`backward()`. The SmolLM2 row is 6 real training steps, not repeated runs (see [SmolLM2](smollm2.md)).

**"1 thread" means one core.** For the 1-thread runs, every program is held to one core by the system (`taskset`).
That matters for PyTorch: with `torch.set_num_threads(1)` alone, its `Linear` and `Conv2d` layers still use several
cores on this machine (measured for one `Linear` pass: 9 ms on the clock, 42 ms of processor time).

## Results

<!-- results:start -->
Machine: Neoverse-N1, 8 cores, Linux aarch64; openjdk version "17.0.21.1" 2026-11-17 LTS; PyTorch 2.15.0+cpu. Each number is the median of 5 runs, with half the gap between the fastest and the slowest run in brackets.

### 1 thread

| Work | mini-torch-java | PyTorch | small-llm-json-cpu | mini-torch-java against PyTorch |
|---|---|---|---|---|
| Matrix product, 512 × 512 times 512 × 512 | 9.45 ms (±2%) | 7.69 ms (±0%) | 13.7 ms (±3%) | 1.2 times slower |
| Matrix product, 2048 × 576 times 576 × 576 | 46.9 ms (±1%) | 36.9 ms (±0%) | 70.8 ms (±3%) | 1.3 times slower |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 98.2 ms (±2%) | 79.2 ms (±1%) | 158 ms (±3%) | 1.2 times slower |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 42.4 ms (±4%) | 43.5 ms (±0%) |  | the same |
| Softmax on 64 rows of 4,096, forward and backward | 1.36 ms (±5%) | 1.79 ms (±1%) |  | 1.3 times faster |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 1.25 ms (±2%) | 2.56 ms (±0%) |  | 2.0 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 1.16 ms (±7%) | 1.18 ms (±1%) |  | the same |
| Digit CNN, one training step (32 images) | 2.04 ms (±19%) | 3.69 ms (±1%) |  | 1.8 times faster |
| Digit CNN, full training (225 steps) | 418 ms (±6%) | 844 ms (±2%) |  | 2.0 times faster |

### 8 threads

| Work | mini-torch-java | PyTorch | small-llm-json-cpu | mini-torch-java against PyTorch |
|---|---|---|---|---|
| Matrix product, 512 × 512 times 512 × 512 | 1.35 ms (±2%) | 1.51 ms (±25%) | 2.15 ms (±12%) | 1.1 times faster |
| Matrix product, 2048 × 576 times 576 × 576 | 6.23 ms (±4%) | 5.04 ms (±6%) | 10.0 ms (±1%) | 1.2 times slower |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 17.2 ms (±2%) | 10.9 ms (±5%) | 23.9 ms (±6%) | 1.6 times slower |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 8.59 ms (±1%) | 6.16 ms (±8%) |  | 1.4 times slower |
| Softmax on 64 rows of 4,096, forward and backward | 0.46 ms (±17%) | 0.46 ms (±10%) |  | the same |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 0.30 ms (±30%) | 2.61 ms (±1%) |  | 8.8 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 0.61 ms (±3%) | 3.92 ms (±2%) |  | 6.4 times faster |
| Digit CNN, one training step (32 images) | 1.11 ms (±3%) | 6.50 ms (±27%) |  | 5.9 times faster |
| Digit CNN, full training (225 steps) | 245 ms (±2%) | 1,231 ms (±19%) |  | 5.0 times faster |
| SmolLM2-135M, one training step (4 examples) | 2,484 ms (±10%) | 2,700 ms (±74%) | 2,062 ms (±14%) (its NumPy version) | 1.1 times faster |

### What the speed work changed

Version 0.2.0 against this version: the same machine, mini-torch-java only. (At 8 threads one run differs from the next by up to 20% on this machine, which other programs use too.)

| Work | Threads | Before | After | Change |
|---|---|---|---|---|
| Matrix product, 512 × 512 times 512 × 512 | 1 | 12.1 ms | 9.45 ms | 1.3 times faster |
| Matrix product, 512 × 512 times 512 × 512 | 8 | 2.08 ms | 1.35 ms | 1.5 times faster |
| Matrix product, 2048 × 576 times 576 × 576 | 1 | 61.0 ms | 46.9 ms | 1.3 times faster |
| Matrix product, 2048 × 576 times 576 × 576 | 8 | 8.96 ms | 6.23 ms | 1.4 times faster |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 1 | 141 ms | 98.2 ms | 1.4 times faster |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 8 | 32.7 ms | 17.2 ms | 1.9 times faster |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 1 | 83.4 ms | 42.4 ms | 2.0 times faster |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 8 | 22.5 ms | 8.59 ms | 2.6 times faster |
| Softmax on 64 rows of 4,096, forward and backward | 1 | 15.4 ms | 1.36 ms | 11.4 times faster |
| Softmax on 64 rows of 4,096, forward and backward | 8 | 3.07 ms | 0.46 ms | 6.6 times faster |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 1 | 11.8 ms | 1.25 ms | 9.5 times faster |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 8 | 2.52 ms | 0.30 ms | 8.5 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 1 | 6.02 ms | 1.16 ms | 5.2 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 8 | 2.28 ms | 0.61 ms | 3.7 times faster |
| Digit CNN, one training step (32 images) | 1 | 4.44 ms | 2.04 ms | 2.2 times faster |
| Digit CNN, one training step (32 images) | 8 | 4.57 ms | 1.11 ms | 4.1 times faster |
| Digit CNN, full training (225 steps) | 1 | 1,002 ms | 418 ms | 2.4 times faster |
| Digit CNN, full training (225 steps) | 8 | 1,011 ms | 245 ms | 4.1 times faster |
| SmolLM2-135M, one training step (4 examples) | 8 | 5,110 ms | 2,484 ms | 2.1 times faster |
<!-- results:end -->

## What the numbers say

Of the 19 comparisons with PyTorch above, mini-torch-java is faster in 10, the same in 3 and slower in 6.

- **Small models and losses are faster.** Training the digit CNN takes half the time of PyTorch on one core and
  a fifth at 8 threads; cross-entropy takes half the time on one core. With tensors this small, PyTorch's fixed
  cost per operation counts more than the arithmetic.
- **Large matrix products on one core are 1.2 to 1.3 times slower**, and with them the Linear layer, which is two
  such products. This is the limit of the approach: PyTorch's product keeps the processor's two multiply-add
  units busy about 90% of the time (36 of the 40 billion operations a second that a loop without memory reaches
  on this core); the loop Java compiles from [`VectorMatMul`](../src/main/java/minitorch/VectorMatMul.java) reaches
  about 72%. Eleven shapes of the inner loop, three orders of walking through memory and loop unrolling were
  measured; none got past that.
- **Conv2d and LayerNorm on one core are level** with PyTorch.
- **At 8 threads** the 512 × 512 product is a little faster than PyTorch's, the larger one 1.2 times slower, and
  Linear and Conv2d 1.4 to 1.6 times slower. (PyTorch runs these two layers in a way of its own: they use
  several cores even when it is told to use one.)
- **PyTorch's times at 8 threads swing a lot on small work.** Its LayerNorm took 3.9 ms in this run and 0.48 ms
  in the run for version 0.2.0; its cross-entropy 2.6 ms and 0.78 ms. Against the faster of those numbers,
  mini-torch-java's LayerNorm (0.61 ms) would be 1.3 times slower, not 6.4 times faster. Other programs use this
  server too: a measurement was repeated if they took more than 1.5 cores during it.
- **The language model:** one training step of SmolLM2-135M takes 2.5 s, against 2.7 s in PyTorch and 2.1 s in
  small-llm-json-cpu's NumPy engine. It took 5.1 s in version 0.2.0.
- **Against the engine it came from** (small-llm-json-cpu's Java engine): the matrix product is 1.5 times faster
  and the Linear layer 1.4 to 1.6 times.

## What made it faster

In the order of how much each one gave:

| Change | Where | What it gave |
|---|---|---|
| A loop of its own for every operation on single numbers, instead of one call per number | [`Tensor`](../src/main/java/minitorch/Tensor.java) | Java compiles each loop to vector instructions |
| The sums over a row in vector loops, with an e^x made for them | [`VectorRows`](../src/main/java/minitorch/VectorRows.java) | softmax and cross-entropy about 10 times faster on one core |
| Loops written as "for i below a limit, i grows by a fixed step" | [`VectorRows`](../src/main/java/minitorch/VectorRows.java) | 2 to 3 times: only then does Java drop the bounds checks and unroll the loop |
| `Linear` and `Conv2d` as one operation each; a transposed table read in place | [`Functional`](../src/main/java/minitorch/nn/Functional.java), [`Matrix`](../src/main/java/minitorch/Matrix.java) | Conv2d 2 times faster; no copy of the 28-million-number output table of SmolLM2 per step |
| The matrix product on blocks of 4 rows by 6 vectors, both tables packed, rows of A stored already repeated, each packed block an array read from place 0 | [`VectorMatMul`](../src/main/java/minitorch/VectorMatMul.java) | 1.3 times on one core |
| Helper threads that stay awake for 0.2 ms after a loop | [`Threads`](../src/main/java/minitorch/Threads.java) | 1.4 to 2 times at 8 threads on short work |
| `Adam` and gradient clipping on all threads; a weight keeps the gradient array it is handed | [`Adam`](../src/main/java/minitorch/optim/Adam.java), [`Tensor`](../src/main/java/minitorch/Tensor.java) | with the grouped packing, a SmolLM2 step with 8 examples went from 5.9 s to 4.5 s |

Two things that were measured and did not help: a wider or narrower block in the product (the five best shapes
are within 5% of each other), and settings of Java's garbage collector.

## Run it yourself

```sh
benchmarks/run.sh my-machine                       # mini-torch-java and PyTorch
benchmarks/run.sh my-machine ../small-llm-json-cpu/java   # also the old engine (built with mvn -DskipTests package)
python benchmarks/report.py benchmarks/results/my-machine.jsonl
```

You need `java` 17+, `mvn` and a `python` with `torch` on the PATH. The results file has one line of JSON per
measurement; `report.py` writes the tables above and the chart from it (give it an older results file as a second
argument for the "what changed" table).

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
