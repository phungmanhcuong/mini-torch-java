# How we know it is right

Real PyTorch is the judge. `tools/record_expected.py` runs each test case in PyTorch and writes the inputs, the
result and the gradients to `expected/`; the Java tests run the same case and compare.

| What | Cases | Checked against PyTorch |
|---|---|---|
| Operations | 112 | the result, and the gradient of every input |
| Layers and losses | 31 | the result, the gradients of the input and of every weight, the weights and running numbers afterwards, the weight names |
| Optimizers, clipping, schedule | 19 | the weights after each of 5 steps |
| The digit reader, 225 training steps | 1 | the loss of every step, and the test score |
| A tiny language model (the SmolLM2 design) | 1 | the scores, every gradient, 4 training steps, the tokens it writes |
| The real SmolLM2-135M | 1 | scores, written tokens and 6 training steps, also against a third program; [SmolLM2](smollm2.md) |

All 331 tests run twice: with Java's vector module, and with the plain loops that are used without it.

- A number counts as the same when it is within 1 part in 100,000 of PyTorch's, plus 1 part in 1,000,000 of the
  biggest number of its tensor: |java - pytorch| <= 0.00001 x |pytorch| + 0.000001 x max|tensor|. Two correct
  programs differ that little because they round 32-bit numbers in a different order.
- A second check uses no PyTorch: each operation's gradient is compared with what a small nudge of the input does
  to the result.
- The digit reader starts from PyTorch's weights and sees the same batches in the same order. Its first 20 losses
  are within 3 parts in 10,000,000 of PyTorch's; after 225 steps both read 353 of the 360 test images right.
  (`./run.sh Digits` starts from Java's own random weights and shuffles, so it prints another score, 351.)
- Weight files go both ways, through Python's `safetensors` package: Java reads a file that Python wrote from a
  PyTorch model, and PyTorch, given a file written by Java, gives the same test score
  (`tools/check_java_weights.py`).
- The tests can fail: `tools/planted.py` plants 5 mistakes, one at a time (a wrong sign in a gradient, Adam without
  its start correction, pooling one row off, BatchNorm that ignores `eval()`, a broadcast gradient on the wrong
  axis), and the tests catch each one.

The tests need only Java: the files in `expected/` are part of the repo. To make them again you need Python with
`torch`, `safetensors` and `scikit-learn`.

## Two PyTorch builds as judges

The expected values in `expected/` were recorded with PyTorch 2.15.0 on Linux (ARM). The same cases recorded with
PyTorch 2.10.0 on macOS give slightly different numbers: the two PyTorch builds differ from each other by up to 3
parts in a million on the operation cases. mini-torch-java passes every test against both sets.

## A thing we learned on the way

The first digit model had a bias in the convolution right before BatchNorm. BatchNorm takes each channel's mean
off: (x + b) - mean(x + b) = x - mean(x), so the bias b drops out. It cannot change the loss: its true gradient
is 0. What arrives instead is rounding noise, around 0.0000001. Adam
divides each gradient by its usual size, so it turns even that noise into full-size steps, and the bias wanders.
The effect showed up as a puzzle: Java and PyTorch agreed for 20 steps and then drifted apart. A run of PyTorch with
64-bit numbers settled it: Java was following the 64-bit run closely, and 32-bit PyTorch was the one drifting. With
the bias removed (`bias=False`, the usual advice before BatchNorm), all three agree for all 225 steps. That is
what was measured; by which path the wandering bias reached the loss of 32-bit PyTorch, we did not track down.

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
