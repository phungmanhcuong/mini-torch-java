# How it works

Training needs, for every weight, its gradient: how much the loss would change if that weight changed a little.
[`Tensor`](../src/main/java/minitorch/Tensor.java) finds them the way PyTorch does:

1. When at least one input wants a gradient (and gradients are not switched off), an operation makes a new tensor
   that remembers its inputs and a small function. Given the new tensor's
   gradient, that function returns the gradient of each input: the chain rule, written once per operation.
2. `loss.backward()` walks from the loss back to the weights and adds up the gradients that reach each one.

The whole mechanism is about 100 lines (`result`, `backward`, `inOrder`); the rest of the class is the operations.

```mermaid
flowchart LR
    x["x (input)"] --> mul["mul"]
    w["w (weight)"] --> mul
    mul --> add["add"]
    b["b (weight)"] --> add
    add --> loss["loss"]
    loss -.->|"gradient 1"| add
    add -.->|"same gradient"| b
    add -.-> mul
    mul -.->|"gradient × x"| w
```

Solid arrows are the forward pass: each operation makes a new tensor and remembers where it came from. Dotted arrows
are `loss.backward()`: the gradient travels back along the same arrows, and each operation says how to pass it on.

## One operation, in full

This is all of `mul` for two tensors:

```java
public Tensor mul(Tensor other) {
    return binary(other, (a, b) -> a * b, (g, a, b) -> g * b, (g, a, b) -> g * a);
}
```

The first function is the result. The other two are the chain rule: from the gradient `g` of the result, the
gradient of `a` is `g * b` and the gradient of `b` is `g * a`. `binary` takes care of shapes that differ
(broadcasting) and of running the loop on all cores.

## The classes to read first

| Class | What to look at |
|---|---|
| [`Tensor`](../src/main/java/minitorch/Tensor.java) | `result` (what an operation hands back), `backward` and `inOrder` (the walk from the loss to the weights) |
| [`Broadcast`](../src/main/java/minitorch/Broadcast.java) | how a small tensor is repeated to fit a bigger one, and how its gradient is added up again |
| [`Module`](../src/main/java/minitorch/nn/Module.java) | how a model finds its weights by name |
| [`Functional`](../src/main/java/minitorch/nn/Functional.java) | `conv2d` as "lay out the windows, then one matrix product per image"; cross-entropy; the norms |
| [`Adam`](../src/main/java/minitorch/optim/Adam.java) | the update rule, with every term explained |
| [`Safetensors`](../src/main/java/minitorch/io/Safetensors.java) | a weight file is a length, a JSON header and raw numbers |

## Where the time goes

Almost all of a training step is matrix products. [`VectorMatMul`](../src/main/java/minitorch/VectorMatMul.java)
uses Java's vector API and all cores; [`MatMul`](../src/main/java/minitorch/MatMul.java) is the plain-loop version
that runs when Java is started without the vector module. Both give each number as the same sum in the same order,
so the result does not depend on the number of threads.

The rest of the speed is in four small classes:

| Class | What it does for speed |
|---|---|
| [`Matrix`](../src/main/java/minitorch/Matrix.java) | reads a table inside an array without copying it, also "turned" (transposed) |
| [`Rows`](../src/main/java/minitorch/Rows.java), [`VectorRows`](../src/main/java/minitorch/VectorRows.java) | the sums over one row that softmax, cross-entropy and the norms need, and silu, several numbers per instruction; its own e^x |
| [`Threads`](../src/main/java/minitorch/Threads.java) | shares a loop out between cores; idle helpers stay awake for a moment, so the next loop starts at once |
| [`SwiGlu`](../src/main/java/minitorch/examples/SwiGlu.java) (SmolLM2 only, not public) | silu(gate) * up and its gradient in one pass each, with the same numbers as `gate.silu().mul(up)` |

Measured speeds, and what each of these changed: [benchmarks](benchmarks.md).

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
