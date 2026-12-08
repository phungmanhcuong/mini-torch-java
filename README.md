<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img alt="mini-torch-java" src="docs/assets/logo-light.svg" width="380">
  </picture>
</p>

<p align="center"><em>A small version of PyTorch in plain Java, with every result checked against the real PyTorch.</em></p>

<p align="center">
  <a href="https://github.com/phungmanhcuong/mini-torch-java/actions/workflows/tests.yml"><img src="https://github.com/phungmanhcuong/mini-torch-java/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://github.com/phungmanhcuong/mini-torch-java/actions/workflows/sonar.yml"><img src="https://github.com/phungmanhcuong/mini-torch-java/actions/workflows/sonar.yml/badge.svg" alt="sonar"></a>
  <img src="https://img.shields.io/badge/java-17%20%7C%2021-ED8B00?logo=openjdk&logoColor=white" alt="Java 17 | 21">
  <img src="https://img.shields.io/badge/dependencies-none-2ea44f" alt="no dependencies">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
</p>

---

mini-torch-java is a library of about 6,000 lines of Java 17 with no dependencies. It has the parts that a normal
PyTorch training program uses: tensors that find their own gradients, layers, losses, optimizers, a data loader and
weight files. It is made for reading and learning, one idea per class, each explained in plain words. It is not a
replacement for PyTorch (CPU only, 32-bit numbers only, far fewer operations).

## Highlights

| | |
|---|---|
| 🧮 **Gradients worked out for you** | `loss.backward()` on about 35 operations with broadcasting, as in PyTorch; [how it works](docs/how-it-works.md) |
| 🧱 **The usual layers** | `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Dropout`, `Conv2d`, `MaxPool2d`, `BatchNorm2d`, `Sequential` |
| 🎯 **Optimizers** | `SGD`, `Adam`, `AdamW`, `StepLR`, gradient clipping, with PyTorch's update rules step for step |
| ✅ **PyTorch is the judge** | 162 cases recorded from real PyTorch: results and every gradient must match; [accuracy](docs/accuracy.md) |
| 🔤 **PyTorch's names** | `x.matmul(w).relu()`, `model.stateDict()`, `optimizer.zeroGrad()`; [the full table](docs/pytorch-to-java.md) |
| 💾 **Weight files Python reads** | safetensors in and out, also the 16-bit files big models ship in |
| 🤖 **Runs a real language model** | SmolLM2-135M gives the same scores and writes the same text as in PyTorch; [SmolLM2](docs/smollm2.md) |
| ⏱️ **Measured, not guessed** | timed against PyTorch and against the engine it came from; [benchmarks](docs/benchmarks.md) |
| 🧪 **Tests that can fail** | 5 planted mistakes, each caught; every test runs twice (vector module, plain loops) |
| 📦 **Nothing to install** | no dependencies; JUnit only for the tests |

## Installation

You need JDK 17 or newer and Maven.

```sh
git clone https://github.com/phungmanhcuong/mini-torch-java && cd mini-torch-java
mvn test            # every test, twice
./run.sh Digits     # a small convolutional network learns to read handwritten digits
```

## A 30-second example

A network with one hidden layer that learns XOR, in PyTorch and here:

```python
# PyTorch
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = torch.nn.Linear(2, 8)
        self.out = torch.nn.Linear(8, 1)

    def forward(self, x):
        return self.out(torch.tanh(self.hidden(x)))

net = Net()
optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
for step in range(500):
    loss = torch.nn.functional.mse_loss(net(inputs), answers)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

```java
// mini-torch-java
final class Net extends Module {
    private final Linear hidden = registerModule("hidden", new Linear(2, 8));
    private final Linear out = registerModule("out", new Linear(8, 1));

    @Override
    public Tensor forward(Tensor x) {
        return out.forward(hidden.forward(x).tanh());
    }
}

Net net = new Net();
Optimizer optimizer = new Adam(net.parameters(), 0.05);
for (int step = 0; step < 500; step++) {
    Tensor loss = Functional.mseLoss(net.forward(inputs), answers);
    optimizer.zeroGrad();
    loss.backward();
    optimizer.step();
}
```

Both are cut from full programs; the Java one is [`Xor.java`](src/main/java/minitorch/examples/Xor.java). Two things
differ: a layer is registered under its name, because Java has no hook that notices `self.hidden = ...`; and a model
is called with `net.forward(x)`.

> [!TIP]
> [Getting started](docs/getting-started.md) walks through the four examples: a line fit, XOR, a digit reader with
> convolutions, and a real language model.

## How it works

```mermaid
flowchart LR
    x["x (input)"] --> mul["mul"]
    w["w (weight)"] --> mul
    mul --> add["add"]
    b["b (weight)"] --> add
    add --> loss["loss"]
    loss -.->|"backward()"| add
    add -.-> b
    add -.-> mul
    mul -.->|"gradient × x"| w
```

Every operation makes a new tensor that remembers its inputs and how to pass a gradient back to them.
`loss.backward()` walks from the loss to the weights along those links. The whole mechanism is about 100 lines of
[`Tensor.java`](src/main/java/minitorch/Tensor.java). Details: [how it works](docs/how-it-works.md).

## How fast it is

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-dark.svg">
    <img alt="Bar chart: time of mini-torch-java relative to PyTorch for each piece of work, at 1 and 8 threads" src="docs/assets/benchmark-light.svg">
  </picture>
</p>

<p align="center"><em>On an 8-core ARM server, against PyTorch: training the small digit model takes half the time on one core and a fifth at 8 threads; cross-entropy half the time; a training step of SmolLM2 about the same (2.5 s against 2.7 s); a large matrix product on one core 1.2 to 1.3 times as long. Bars show time relative to PyTorch (log scale; left of the line is faster). Method and numbers: <a href="docs/benchmarks.md">benchmarks</a>.</em></p>

## Documentation

| Guide | What is in it |
|---|---|
| [Getting started](docs/getting-started.md) | Build, run the examples, write a first model, save and load weights |
| [PyTorch name, Java name](docs/pytorch-to-java.md) | Every supported call next to its PyTorch twin |
| [How it works](docs/how-it-works.md) | How gradients are found; the classes to read first |
| [How we know it is right](docs/accuracy.md) | The cases recorded from PyTorch, the tolerance, the planted mistakes |
| [Benchmarks](docs/benchmarks.md) | Speed against PyTorch and the engine it came from, on an 8-core ARM server |
| [SmolLM2](docs/smollm2.md) | A 135-million-weight language model on this library, checked against two other programs |
| [What is different from PyTorch](docs/differences.md) | What is left out, and what behaves differently on purpose |

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the setup and the checks. Changes
are listed in [CHANGELOG.md](CHANGELOG.md).

## License

[Apache-2.0](LICENSE). Not affiliated with the PyTorch project; see [NOTICE](NOTICE) for credits (the digits data,
and the engine's origin in [small-llm-json-cpu](https://github.com/phungmanhcuong/small-llm-json-cpu)).
