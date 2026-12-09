# Getting started

## What you need

JDK 17 or newer and Maven. The library itself has no dependencies; JUnit is used only by the tests.

```sh
git clone https://github.com/phungmanhcuong/mini-torch-java && cd mini-torch-java
mvn test              # every test, twice: with Java's vector module and with plain loops
```

To use it in your own project, build the jar (`mvn -DskipTests package`, then `target/mini-torch-java-0.3.1.jar`) and
start Java with `--add-modules jdk.incubator.vector`. Without that option everything still works, on slower loops.

## Run the examples

```sh
./run.sh FitLine      # 1: find the line through six points
./run.sh Xor          # 2: a network with one hidden layer learns XOR
./run.sh Digits       # 3: a small convolutional network reads handwritten digits
./run.sh TrainLoop run.safetensors   # 5: a whole training program; run it twice, the second goes on from the file
```

```text
y = 2.000 * x + 1.000   (the points were made with y = 2 * x + 1)
0 xor 0 = -0.000   0 xor 1 = 1.000   1 xor 0 = 1.000   1 xor 1 = 0.000
epoch 5: last loss 0.0496, test 351 of 360 right (97.5%)
```

The digit reader trains on 1,437 images of 8 × 8 pixels and is tested on 360 it has never seen. Example 4, a real
language model, needs weight files: see [SmolLM2](smollm2.md).

| Example | File | What it shows |
|---|---|---|
| 1 | [`FitLine.java`](../src/main/java/minitorch/examples/FitLine.java) | the smallest training loop: two weights, a loss, `backward()`, a step |
| 2 | [`Xor.java`](../src/main/java/minitorch/examples/Xor.java) | writing a model as a class that extends `Module` |
| 3 | [`Digits.java`](../src/main/java/minitorch/examples/Digits.java) | convolution, BatchNorm, pooling; training and test mode; saving weights |
| 4 | [`SmolLm.java`](../src/main/java/minitorch/examples/SmolLm.java) | a 135-million-weight language model from the same operations |
| 5 | [`TrainLoop.java`](../src/main/java/minitorch/examples/TrainLoop.java) | a whole training program: random split, shuffled batches, AdamW, warm-up and cosine schedule, clipping, a checkpoint to stop and go on |

## Your first model

A network with one hidden layer that learns XOR:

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

Both are cut from full programs: `inputs` has shape (4, 2) and holds the pairs (0,0), (0,1), (1,0), (1,1);
`answers` has shape (4, 1), a column like the model's output, and holds 0, 1, 1, 0. The whole Java program is [`Xor.java`](../src/main/java/minitorch/examples/Xor.java).

Two things Java makes you write that Python does not. A layer is registered under its name
(`registerModule("hidden", ...)`): PyTorch notices a layer at the moment it is stored in `self.hidden`, and Java
has no such hook. A layer you forget to register still runs in `forward()`, but the model cannot see it:
`parameters()` leaves it out, so its weights are never trained; `eval()` and `train()` do not reach it, so a
Dropout or BatchNorm stays in the wrong mode; and `stateDict()` and `loadStateDict()` leave it out, so it is neither
saved nor loaded. (A `Parameter` is a tensor that already wants
a gradient, so an optimizer can train it. Layers make their own; a single weight of your own is registered with
`registerParameter`, and numbers that are saved but not trained with `registerBuffer`.) And a model is called with
`net.forward(x)`, because Java has no `net(x)`.

## The three lines of every training step

```java
optimizer.zeroGrad();   // forget the last step's gradients
loss.backward();        // find this step's gradients
optimizer.step();       // move every weight a little, against its gradient
```

Leave out `zeroGrad()` and each `backward()` adds to the old gradients. Call `model.eval()` before testing and
`model.train()` before training again: Dropout and BatchNorm behave differently in the two modes.

## Save and load

```java
Safetensors.save(model.stateDict(), Path.of("model.safetensors"));
model.loadStateDict(Safetensors.load(Path.of("model.safetensors")));
```

The file is in the safetensors format. Python reads it with `safetensors.torch.load_file`, and a file that Python
wrote from a PyTorch model with the same layer names loads here.

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
