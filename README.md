# mini-torch-java

A small version of PyTorch, written in Java 17 with no libraries. It has the parts that a normal PyTorch training
program uses: tensors that find their own gradients, layers, losses, optimizers, a data loader and weight files.
Every calculation is checked against real PyTorch.

It is made for reading and learning: about 4,000 lines, one idea per class, each class explained in plain words.
It is not a replacement for PyTorch (CPU only, 32-bit numbers only, far fewer operations) and it is not affiliated
with the PyTorch project.

## The same program in PyTorch and in Java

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
`answers` has shape (4, 1), a column like the model's output, and holds 0, 1, 1, 0. The whole Java program is [`Xor.java`](src/main/java/minitorch/examples/Xor.java).

Two things Java makes you write that Python does not. A layer is registered under its name
(`registerModule("hidden", ...)`): PyTorch notices a layer at the moment it is stored in `self.hidden`, and Java
has no such hook. A layer you forget to register still runs in `forward()`, but the model cannot see it:
`parameters()` leaves it out, so its weights are never trained; `eval()` and `train()` do not reach it, so a
Dropout or BatchNorm stays in the wrong mode; and `stateDict()` and `loadStateDict()` leave it out, so it is neither
saved nor loaded. (A `Parameter` is a tensor that already wants
a gradient, so an optimizer can train it. Layers make their own; a single weight of your own is registered with
`registerParameter`, and numbers that are saved but not trained with `registerBuffer`.) And a model is called with
`net.forward(x)`, because Java has no `net(x)`.

## Run it

You need JDK 17 or newer and Maven.

```sh
mvn test              # every test, twice: with Java's vector module and with plain loops
./run.sh FitLine      # example 1: find the line through six points
./run.sh Xor          # example 2: the network above
./run.sh Digits       # example 3: a small convolutional network reads handwritten digits
```

What the examples print (on an Apple M1 Pro; of the digit reader, the last two of its six lines):

```text
y = 2.000 * x + 1.000   (the points were made with y = 2 * x + 1)
0 xor 0 = -0.000   0 xor 1 = 1.000   1 xor 0 = 1.000   1 xor 1 = 0.000
epoch 5: last loss 0.0496, test 351 of 360 right (97.5%)
trained in 0.7 seconds
```

The digit reader trains on 1,437 images of 8 x 8 pixels and is tested on 360 it has never seen. PyTorch needs the
same 0.7 seconds for the same 225 steps on that machine. The model is tiny, so this says little about big models.

## PyTorch name, Java name

| PyTorch | Here | Notes |
|---|---|---|
| `torch.tensor([[1., 2.], [3., 4.]])` | `Torch.tensor(new float[][] {{1, 2}, {3, 4}})` | one number, shape (): `Torch.scalar(2.5)` (`Torch.tensor(5f)` has shape (1), not ()); one axis: `Torch.tensor(1f, 2.5f, 3f)`; any shape: `Torch.tensor(new float[] {0, 1, 1, 0}, 4, 1)`. A decimal number given to `Torch.tensor` needs an `f` |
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
| `torch.nn.Module`, `Parameter`, `Sequential` | `Module`, `Parameter`, `Sequential` | |
| `Linear`, `Embedding`, `LayerNorm`, `Dropout`, `ReLU`, `Tanh`, `Sigmoid`, `Flatten` | the same | as in PyTorch, the `Flatten` layer keeps the batch axis (`x.flatten(1)`), while `x.flatten()` makes one axis of everything |
| `Conv2d(1, 8, 3, padding=1, bias=False)` | `new Conv2d(1, 8, 3, 1, 1, false)` | in, out, kernel, stride, padding, bias: Java has no named arguments |
| `MaxPool2d(2)`, `BatchNorm2d(8)` | `new MaxPool2d(2)`, `new BatchNorm2d(8)` | as in PyTorch, the stride of `MaxPool2d` is its kernel size unless given: `new MaxPool2d(kernel, stride, padding)`; `new BatchNorm2d(channels, eps, momentum)` |
| `CrossEntropyLoss`, `MSELoss` | the same | `CrossEntropyLoss` takes raw scores of shape (rows, classes), before any softmax, and the right classes as an `int[]`; `new CrossEntropyLoss(ignoreIndex)` sets the class number that marks rows to leave out (-100 by default); there are no class weights. `MSELoss` takes two tensors of one shape |
| `torch.nn.functional` | `Functional` | |
| `model.parameters()`, `named_parameters()`, `state_dict()`, `load_state_dict()`, `train()`, `eval()` | `parameters()`, `namedParameters()`, `stateDict()`, `loadStateDict()`, `train()`, `eval()` | the names in the state are PyTorch's |
| `torch.nn.utils.clip_grad_norm_` | `Utils.clipGradNorm` | |
| `torch.optim.SGD`, `Adam`, `AdamW`, `lr_scheduler.StepLR` | `SGD`, `Adam`, `AdamW`, `StepLR` | `SGD(parameters, lr, momentum, weightDecay)`: there is no dampening in between. `Adam(parameters, lr, beta1, beta2, eps, weightDecay)`: the two betas are separate numbers. Shorter forms exist: `new SGD(parameters, lr)`, `new Adam(parameters, lr)`. `new StepLR(optimizer, stepSize, gamma)`, then `schedule.step()` once per epoch |
| `TensorDataset`, `DataLoader` | the same | `new DataLoader(new TensorDataset(x, y), batchSize, shuffle)`, then `for (Tensor[] batch : loader)`: `batch[0]` is a batch of `x`, `batch[1]` of `y`. Class numbers for `CrossEntropyLoss` must be an `int[]`, so `Digits.java` cuts its batches by hand |
| `safetensors.torch.save_file(model.state_dict(), path)` | `Safetensors.save(model.stateDict(), path)` | the safetensors format, not the pickle format of `torch.save`; in Python, read it with `safetensors.torch.load_file` |

## How it finds gradients

Training needs, for every weight, its gradient: how much the loss would change if that weight changed a little.
[`Tensor`](src/main/java/minitorch/Tensor.java) finds them the way PyTorch does:

1. When at least one input wants a gradient (and gradients are not switched off), an operation makes a new tensor
   that remembers its inputs and a small function. Given the new tensor's
   gradient, that function returns the gradient of each input: the chain rule, written once per operation.
2. `loss.backward()` walks from the loss back to the weights and adds up the gradients that reach each one.

The whole mechanism is about 100 lines (`result`, `backward`, `inOrder`); the rest of the class is the operations.

## How we know it is right

Real PyTorch is the judge. `tools/record_expected.py` runs each test case in PyTorch 2.10.0 and writes the inputs,
the result and the gradients to `expected/`; the Java tests run the same case and compare.

| What | Cases | Checked against PyTorch |
|---|---|---|
| Operations | 110 | the result, and the gradient of every input |
| Layers and losses | 29 | the result, the gradients of the input and of every weight, the weights and running numbers afterwards, the weight names |
| Optimizers, clipping, schedule | 19 | the weights after each of 5 steps |
| The digit reader, 225 training steps | 1 | the loss of every step, and the test score |

- A number counts as the same when it is within 1 part in 100,000 of PyTorch's, plus 1 part in 1,000,000 of the
  biggest number of its tensor: |java - pytorch| <= 0.00001 x |pytorch| + 0.000001 x max|tensor|. Two correct
  programs differ that little because they round 32-bit numbers in a different order.
- A second check uses no PyTorch: each operation's gradient is compared with what a small nudge of the input does
  to the result.
- For this comparison the digit reader starts from PyTorch's weights and sees the same batches in the same order.
  Its first 20 losses are within 3 parts in 10,000,000 of PyTorch's; after 225 steps both read 353 of the 360 test
  images right. (`./run.sh Digits` above starts from Java's own random weights and shuffles, so it prints another
  score, 351.)
- Weight files go both ways, through Python's `safetensors` package: Java reads a file that Python wrote from a
  PyTorch model, and PyTorch, given a file written by Java, gives the same test score
  (`tools/check_java_weights.py`).
- The tests can fail: `tools/planted.py` plants 5 mistakes, one at a time (a wrong sign in a gradient, Adam without
  its start correction, pooling one row off, BatchNorm that ignores `eval()`, a broadcast gradient on the wrong
  axis), and the tests catch each one.

The tests need only Java: the files in `expected/` are part of the repo. To make them again you need Python with
`torch`, `safetensors` and `scikit-learn`.

## A thing we learned on the way

The first digit model had a bias in the convolution right before BatchNorm. BatchNorm takes each channel's mean
off: (x + b) - mean(x + b) = x - mean(x), so the bias b drops out. It cannot change the loss: its true gradient
is 0. What arrives instead is rounding noise, around 0.0000001. Adam
divides each gradient by its usual size, so it turns even that noise into full-size steps, and the bias wanders.
The effect showed up as a puzzle: Java and PyTorch agreed for 20 steps and then drifted apart. A run of PyTorch with
64-bit numbers settled it: Java was following the 64-bit run closely, and 32-bit PyTorch was the one drifting. With
the bias removed (`bias=False`, the usual advice before BatchNorm), all three agree for all 225 steps. That is
what was measured; by which path the wandering bias reached the loss of 32-bit PyTorch, we did not track down.

## What is left out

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
- Losses give the mean (no `reduction="sum"` or `"none"`). `SGD` has no dampening and no Nesterov momentum; `Adam`
  has no amsgrad.
- A layer needs at least one channel: `Conv2d` and `BatchNorm2d` refuse 0.
- Starting weights use Java's random numbers. A seed gives the same weights on every run, but not the weights
  PyTorch makes from that seed. To start from the same weights, load them from a file.
- Hundreds of other PyTorch operations.

## Where things are

| Folder | What |
|---|---|
| `src/main/java/minitorch/` | `Tensor` (numbers and gradients), `Torch` (making tensors), `Shape`, broadcasting, the matrix product |
| `src/main/java/minitorch/nn/` | `Module`, the layers, the losses, `Functional` |
| `src/main/java/minitorch/optim/` | `SGD`, `Adam`, `AdamW`, `StepLR` |
| `src/main/java/minitorch/data/` | `Dataset`, `TensorDataset`, `DataLoader` |
| `src/main/java/minitorch/io/` | weight files |
| `src/main/java/minitorch/examples/` | the three examples |
| `expected/` | what PyTorch gave for every test case |
| `tools/` | the Python scripts that write `expected/` and `data/`, and the planted-mistake check |
| `data/digits.csv` | 1,797 handwritten digits, 8 x 8 pixels |

## Credits

The engine (tensors with gradients, the fast matrix product, modules) started from the Java half of
[small-llm-json-cpu](https://github.com/phungmanhcuong/small-llm-json-cpu), by the same author, and was made
general here.

The digit images: E. Alpaydin and C. Kaynak, "Optical Recognition of Handwritten Digits", UCI Machine Learning
Repository, 1998 (CC BY 4.0), in the form that scikit-learn ships; `tools/make_digits.py` puts them in a fixed
random order.

PyTorch is a trademark of The Linux Foundation. This project only follows its names so that code reads alike.

## Licence

Apache License 2.0: see [LICENSE](LICENSE).
