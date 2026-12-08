# Benchmarks

How fast is it? Slower than PyTorch, which hands its matrix products to a hand-tuned math library written in C and
assembly. This page says by how much, measured, and what was done about the worst cases.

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
| Matrix product, 512 × 512 times 512 × 512 | 12.1 ms (±1%) | 7.47 ms (±0%) | 12.0 ms (±0%) | 1.6 times slower |
| Matrix product, 2048 × 576 times 576 × 576 | 61.0 ms (±1%) | 36.7 ms (±0%) | 59.0 ms (±3%) | 1.7 times slower |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 141 ms (±0%) | 45.9 ms (±2%) | 137 ms (±0%) | 3.1 times slower |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 83.4 ms (±1%) | 36.3 ms (±1%) |  | 2.3 times slower |
| Softmax on 64 rows of 4,096, forward and backward | 15.4 ms (±0%) | 1.88 ms (±3%) |  | 8.2 times slower |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 11.8 ms (±1%) | 2.62 ms (±1%) |  | 4.5 times slower |
| LayerNorm on 64 rows of 4,096, forward and backward | 6.02 ms (±0%) | 1.23 ms (±1%) |  | 4.9 times slower |
| Digit CNN, one training step (32 images) | 4.44 ms (±0%) | 4.19 ms (±3%) |  | 1.1 times slower |
| Digit CNN, full training (225 steps) | 1,002 ms (±0%) | 867 ms (±5%) |  | 1.2 times slower |

### 8 threads

| Work | mini-torch-java | PyTorch | small-llm-json-cpu | mini-torch-java against PyTorch |
|---|---|---|---|---|
| Matrix product, 512 × 512 times 512 × 512 | 2.08 ms (±3%) | 1.49 ms (±8%) | 2.03 ms (±4%) | 1.4 times slower |
| Matrix product, 2048 × 576 times 576 × 576 | 8.96 ms (±3%) | 6.66 ms (±5%) | 8.19 ms (±5%) | 1.3 times slower |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 32.7 ms (±1%) | 11.3 ms (±11%) | 25.4 ms (±1%) | 2.9 times slower |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 22.5 ms (±2%) | 6.71 ms (±66%) |  | 3.4 times slower |
| Softmax on 64 rows of 4,096, forward and backward | 3.07 ms (±5%) | 3.02 ms (±3%) |  | the same |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 2.52 ms (±24%) | 0.78 ms (±142%) |  | 3.2 times slower |
| LayerNorm on 64 rows of 4,096, forward and backward | 2.28 ms (±3%) | 0.48 ms (±14%) |  | 4.7 times slower |
| Digit CNN, one training step (32 images) | 4.57 ms (±0%) | 5.10 ms (±27%) |  | 1.1 times faster |
| Digit CNN, full training (225 steps) | 1,011 ms (±1%) | 1,325 ms (±13%) |  | 1.3 times faster |
| SmolLM2-135M, one training step (4 examples) | 5,110 ms (±11%) | 2,294 ms (±31%) | 2,125 ms (±47%) (its NumPy version) | 2.2 times slower |

### What the speed work changed

The first run of this benchmark showed where the time went; four operations were then rewritten (softmax, cross-entropy, LayerNorm and RMSNorm: one pass per row, on all cores). Same machine, mini-torch-java only, the rewritten operations only. (Work whose code did not change moved by up to 20% between the two runs at 8 threads: that is how much one run differs from the next.)

| Work | Threads | Before | After | Change |
|---|---|---|---|---|
| Softmax on 64 rows of 4,096, forward and backward | 1 | 15.5 ms | 15.4 ms | no real change |
| Softmax on 64 rows of 4,096, forward and backward | 8 | 14.5 ms | 3.07 ms | 4.7 times faster |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 1 | 11.8 ms | 11.8 ms | no real change |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 8 | 11.8 ms | 2.52 ms | 4.7 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 1 | 48.0 ms | 6.02 ms | 8.0 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 8 | 22.8 ms | 2.28 ms | 10.0 times faster |
<!-- results:end -->

## What the numbers say

- **Against the engine it came from:** the matrix product is the same code, and it shows: 12.1 ms
  against 12.0 ms at 1 thread. The Linear layer is 1.3 times slower at 8 threads: the general
  version copies the weight table to turn it, and adds a bias; the old one did neither.
- **Against PyTorch, matrix products:** 1.6 times slower at 1 thread and 1.4 times at 8. PyTorch's product
  comes from a math library tuned by hand for each processor; this one is 200 lines of Java with the vector API.
- **Layers built on the product** (Linear, Conv2d) are 3.1 to 3.4 times slower: on top of the product, every
  step makes a new array, where PyTorch reuses memory.
- **A whole small model** is close: one training step of the digit CNN takes 4.4 ms against 4.2 ms at 1
  thread. With tensors this small, the fixed cost per operation counts more than the arithmetic.
- **PyTorch's times at 8 threads vary a lot** on small work (see the brackets): its thread pool costs more than
  it saves there. Read those rows as "about the same", not to the decimal.
- **The language model:** 5.1 s per training step against 2.3 s in PyTorch and 2.1 s in
  small-llm-json-cpu's NumPy engine, which has attention fused by hand.

## Run it yourself

```sh
benchmarks/run.sh my-machine                       # mini-torch-java and PyTorch
benchmarks/run.sh my-machine ../small-llm-json-cpu/java   # also the old engine (built with mvn -DskipTests package)
python benchmarks/report.py benchmarks/results/my-machine.jsonl
```

You need `java` 17+, `mvn` and a `python` with `torch` on the PATH. The results file has one line of JSON per
measurement; `report.py` writes the tables above and the chart from it.

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
