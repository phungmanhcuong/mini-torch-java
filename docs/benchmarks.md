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

**Java's switches.** mini-torch-java runs with two switches of the Java machine that make its matrix product
about 10% faster (see "What Java itself offers").

**"1 thread" means one core.** For the 1-thread runs, every program is held to one core by the system (`taskset`).
That matters for PyTorch: with `torch.set_num_threads(1)` alone, its `Linear` and `Conv2d` layers still use several
cores on this machine (measured for one `Linear` pass: 9 ms on the clock, 42 ms of processor time).

## Results

<!-- results:start -->
Machine: Neoverse-N1, 8 cores, Linux aarch64; openjdk version "17.0.21.1" 2026-11-17 LTS; PyTorch 2.15.0+cpu. Each number is the median of 5 runs, with half the gap between the fastest and the slowest run in brackets.

### 1 thread

| Work | mini-torch-java | PyTorch | small-llm-json-cpu | mini-torch-java against PyTorch |
|---|---|---|---|---|
| Matrix product, 512 × 512 times 512 × 512 | 9.15 ms (±11%) | 7.49 ms (±0%) | 13.7 ms (±3%) | 1.2 times slower |
| Matrix product, 2048 × 576 times 576 × 576 | 43.9 ms (±1%) | 36.9 ms (±0%) | 70.8 ms (±3%) | 1.2 times slower |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 92.7 ms (±1%) | 80.6 ms (±0%) | 158 ms (±3%) | 1.2 times slower |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 40.2 ms (±2%) | 43.6 ms (±0%) |  | 1.1 times faster |
| Softmax on 64 rows of 4,096, forward and backward | 1.30 ms (±3%) | 1.84 ms (±1%) |  | 1.4 times faster |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 1.73 ms (±0%) | 2.61 ms (±1%) |  | 1.5 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 1.13 ms (±7%) | 1.23 ms (±1%) |  | 1.1 times faster |
| Digit CNN, one training step (32 images) | 2.10 ms (±23%) | 3.75 ms (±1%) |  | 1.8 times faster |
| Digit CNN, full training (225 steps) | 423 ms (±8%) | 858 ms (±2%) |  | 2.0 times faster |

### 8 threads

| Work | mini-torch-java | PyTorch | small-llm-json-cpu | mini-torch-java against PyTorch |
|---|---|---|---|---|
| Matrix product, 512 × 512 times 512 × 512 | 1.69 ms (±7%) | 1.51 ms (±5%) | 2.15 ms (±12%) | 1.1 times slower |
| Matrix product, 2048 × 576 times 576 × 576 | 7.20 ms (±7%) | 5.68 ms (±16%) | 10.0 ms (±1%) | 1.3 times slower |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 13.3 ms (±3%) | 11.9 ms (±13%) | 23.9 ms (±6%) | 1.1 times slower |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 7.48 ms (±7%) | 15.3 ms (±2%) |  | 2.0 times faster |
| Softmax on 64 rows of 4,096, forward and backward | 0.45 ms (±12%) | 3.02 ms (±2%) |  | 6.8 times faster |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 0.24 ms (±20%) | 0.46 ms (±19%) |  | 1.9 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 0.39 ms (±6%) | 0.53 ms (±48%) |  | 1.3 times faster |
| Digit CNN, one training step (32 images) | 1.23 ms (±10%) | 5.39 ms (±40%) |  | 4.4 times faster |
| Digit CNN, full training (225 steps) | 263 ms (±6%) | 1,286 ms (±25%) |  | 4.9 times faster |
| SmolLM2-135M, one training step (4 examples) | 2,128 ms (±17%) | 2,700 ms (±74%) | 2,062 ms (±14%) (its NumPy version) | 1.3 times faster |

### What the speed work changed

Version 0.2.0 against this version: the same machine, mini-torch-java only. (At 8 threads one run differs from the next by up to 20% on this machine, which other programs use too.)

| Work | Threads | Before | After | Change |
|---|---|---|---|---|
| Matrix product, 512 × 512 times 512 × 512 | 1 | 12.1 ms | 9.15 ms | 1.3 times faster |
| Matrix product, 512 × 512 times 512 × 512 | 8 | 2.08 ms | 1.69 ms | 1.2 times faster |
| Matrix product, 2048 × 576 times 576 × 576 | 1 | 61.0 ms | 43.9 ms | 1.4 times faster |
| Matrix product, 2048 × 576 times 576 × 576 | 8 | 8.96 ms | 7.20 ms | 1.2 times faster |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 1 | 141 ms | 92.7 ms | 1.5 times faster |
| Linear layer 576 → 576 on 2,048 rows, forward and backward | 8 | 32.7 ms | 13.3 ms | 2.5 times faster |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 1 | 83.4 ms | 40.2 ms | 2.1 times faster |
| Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward | 8 | 22.5 ms | 7.48 ms | 3.0 times faster |
| Softmax on 64 rows of 4,096, forward and backward | 1 | 15.4 ms | 1.30 ms | 11.8 times faster |
| Softmax on 64 rows of 4,096, forward and backward | 8 | 3.07 ms | 0.45 ms | 6.9 times faster |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 1 | 11.8 ms | 1.73 ms | 6.8 times faster |
| Cross-entropy on 64 rows of 4,096 classes, forward and backward | 8 | 2.52 ms | 0.24 ms | 10.6 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 1 | 6.02 ms | 1.13 ms | 5.3 times faster |
| LayerNorm on 64 rows of 4,096, forward and backward | 8 | 2.28 ms | 0.39 ms | 5.8 times faster |
| Digit CNN, one training step (32 images) | 1 | 4.44 ms | 2.10 ms | 2.1 times faster |
| Digit CNN, one training step (32 images) | 8 | 4.57 ms | 1.23 ms | 3.7 times faster |
| Digit CNN, full training (225 steps) | 1 | 1,002 ms | 423 ms | 2.4 times faster |
| Digit CNN, full training (225 steps) | 8 | 1,011 ms | 263 ms | 3.8 times faster |
| SmolLM2-135M, one training step (4 examples) | 8 | 5,110 ms | 2,128 ms | 2.4 times faster |
<!-- results:end -->

## What the numbers say

Of the 19 comparisons with PyTorch above, mini-torch-java is faster in 13 and slower in 6.

- **Small models and losses are faster.** Training the digit CNN takes half the time of PyTorch on one core and
  a fifth at 8 threads; softmax and cross-entropy take two thirds of the time on one core. With tensors this
  small, PyTorch's fixed cost per operation counts more than the arithmetic.
- **Conv2d and LayerNorm are a little faster** on one core (1.1 times).
- **Large matrix products are 1.1 to 1.3 times slower**, and with them the Linear layer, which is two such
  products. This is the limit of the approach, and the section "What Java itself offers" below says why:
  PyTorch's product keeps the processor's two multiply-add units busy about 90% of the time (36 of the 40 billion
  operations a second that a loop without memory reaches on this core); the loop Java compiles from
  [`VectorMatMul`](../src/main/java/minitorch/VectorMatMul.java) reaches 74 to 78%.
- **PyTorch's times at 8 threads swing a lot.** Its Conv2d took 15.3 ms in this run and 6.2 ms in the run
  before; its softmax 3.0 ms and 0.46 ms; its LayerNorm 0.53 ms and 3.9 ms. So read the 8-thread rows as "which
  one is usually ahead", not to the decimal. mini-torch-java's times move too, by up to 40%. Other programs use
  this server: a measurement was repeated if they took more than 1.5 cores during it.
- **The language model:** one training step of SmolLM2-135M takes 2.1 s, against 2.7 s in PyTorch and 2.1 s in
  small-llm-json-cpu's NumPy engine. It took 5.1 s in version 0.2.0.
- **Against the engine it came from** (small-llm-json-cpu's Java engine): the matrix product is 1.3 to 1.6 times
  faster and the Linear layer 1.7 to 1.8 times.

## What Java itself offers

After the code changes below, the question was what else Java 17 can do for the matrix product. Each idea was
taken from what the makers of Java's compiler and vector API have written, and then measured here on one core
(512 × 512 product; 9.6 ms before):

| Idea | Where it comes from | Measured |
|---|---|---|
| Start every array's numbers at a multiple of 16 bytes (`-XX:ObjectAlignmentInBytes=16`), so a vector never lies across two cache lines | Java aligns objects to 8 bytes; a garbage collector may move arrays | 5% faster; **used** |
| Let the compiler unroll loops with a big body (`-XX:LoopUnrollLimit=400`; its limit on ARM is 60) | the compiler's own settings (`java -XX:+PrintFlagsFinal`) | 5% faster on products, nothing lost elsewhere; **used** |
| Unroll the loop by hand, four steps per pass | advice from the author of Java's BLAS port: fewer counting instructions per multiply-add | 3% faster; the compiler switch does the same without 100 more lines |
| Switch the vector API's bounds checks off (`jdk.incubator.vector.VECTOR_ACCESS_OOB_CHECK=0`) | a switch for investigations in the vector API | slower: 13.0 ms |
| No tiered compilation (`-XX:-TieredCompilation`) | advice for benchmarks from the vector API's lead | no real change |
| No safepoint checks in counted loops, another instruction order, huge memory pages, another garbage collector | compiler and memory switches | no real change, or slower |
| A different shape of block (11 shapes), order of walking through memory (3), length of a pass (11) | the method of the BLIS library | the best ones are within 5% of each other |

What remains is a gap of 15 to 22% on one core, and it has a known reason. A processor core does at most two
multiply-adds per step, and for each multiply-add Java's compiled loop runs 1.8 instructions in all (the loads
and the counting included); a loop written by hand in assembly needs fewer. One reason: ARM has an instruction
that multiplies by one number picked out of a vector, and Java's vector API cannot ask for it, so every number
of A must be stored four times over and loaded as a vector of its own. The author of a Java port of the BLAS
library (netlib) reports the same wall: 15 against 25 billion operations a second on his machine. The two switches are
in [`run.sh`](../run.sh) and [`benchmarks/run.sh`](../benchmarks/run.sh); the old engine runs without them,
because they make it slower (19.7 ms against 13.7 ms).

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
