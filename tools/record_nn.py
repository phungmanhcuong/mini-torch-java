"""Runs the torch.nn test cases in real PyTorch and writes what it gives to src/test/resources/nn/*.json. The Java
tests read those files, so they do not need Python.
   python3 tools/record_nn.py            every file
   python3 tools/record_nn.py init       one file

   Each file has its own seed: adding a case to one file leaves the others as they are."""
import json
import pathlib
import sys

import torch
from torch import nn

OUT = pathlib.Path(__file__).resolve().parent.parent / "src" / "test" / "resources" / "nn"
torch.set_default_dtype(torch.float32)


def box(t):
    """A tensor as plain JSON: its shape and its numbers, row after row."""
    t = t.detach().to(torch.float32)
    return {"shape": list(t.shape), "data": [float(x) for x in t.reshape(-1)]}


def shaken(layer):
    """The layer with every weight and buffer moved off its tidy start (ones, zeros), so that each one matters."""
    with torch.no_grad():
        for name, value in layer.state_dict().items():
            if name.endswith("num_batches_tracked"):
                continue
            value.add_(torch.randn(value.shape) * 0.3)
            if name.endswith("running_var"):
                value.abs_().add_(0.5)
    return layer


def off(points, gap=0.05):
    """Random numbers that keep away from the given corner points, where a slope jumps, by at least the gap."""
    def make(*shape):
        t = torch.randn(*shape) * 2
        for point in points:
            near = (t - point).abs() < gap
            t = torch.where(near, t + 2 * gap, t)
        return t
    return make


def case(name, layer, inputs, call=None, fixed=(), **more):
    """One case: a layer (or None) with its weights, the inputs, the result, random weights for the result (the
    "loss" is sum(result * weights), so the gradients are not all 1), and the gradient of every input and weight.
    fixed: tensors the call gets after the inputs, without a gradient. more: plain values the Java side needs."""
    leaves = [t.clone().requires_grad_(True) for t in inputs]
    state = {k: box(v) for k, v in layer.state_dict().items()} if layer is not None else {}
    args = leaves + list(fixed)
    out = call(layer, *args) if call else layer(*args)
    weights = torch.randn(out.shape)
    (out * weights).sum().backward()
    recorded = {"name": name, "state": state, "inputs": [box(t) for t in inputs], "fixed": [box(t) for t in fixed],
                "out": box(out), "weights": box(weights),
                "grads": [box(t.grad if t.grad is not None else torch.zeros_like(t)) for t in leaves]}
    if layer is not None:
        recorded["param_grads"] = {k: box(v.grad if v.grad is not None else torch.zeros_like(v))
                                   for k, v in layer.named_parameters()}
        recorded["state_after"] = {k: box(v) for k, v in layer.state_dict().items()}
    recorded.update(more)
    return recorded


def spread(t):
    """What a test can compare of random numbers: how many, their mean, spread, ends, and five cut points."""
    t = t.detach().double().reshape(-1)
    cuts = torch.quantile(t, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.float64))
    return {"count": t.numel(), "mean": float(t.mean()), "std": float(t.std()), "min": float(t.min()),
            "max": float(t.max()), "cuts": [float(c) for c in cuts]}


def init_cases():
    """The spread of the numbers each torch.nn.init function draws, and of each layer's starting weights."""
    torch.manual_seed(0)
    init = nn.init
    c = []
    add = lambda name, t: c.append({"name": name, **spread(t)})
    w = lambda: torch.empty(300, 200)
    add("uniform", init.uniform_(w(), -0.3, 0.7))
    add("normal", init.normal_(w(), 0.5, 2.0))
    add("xavier_uniform", init.xavier_uniform_(w()))
    add("xavier_uniform_gain", init.xavier_uniform_(w(), gain=init.calculate_gain("tanh")))
    add("xavier_normal", init.xavier_normal_(w()))
    add("xavier_normal_conv", init.xavier_normal_(torch.empty(40, 30, 5, 5), gain=2.0))
    add("kaiming_uniform", init.kaiming_uniform_(w()))
    add("kaiming_uniform_fan_out_relu", init.kaiming_uniform_(w(), mode="fan_out", nonlinearity="relu"))
    add("kaiming_uniform_leaky", init.kaiming_uniform_(w(), a=0.2))
    add("kaiming_normal", init.kaiming_normal_(w()))
    add("kaiming_normal_conv_fan_out", init.kaiming_normal_(torch.empty(40, 30, 5, 5), mode="fan_out",
                                                            nonlinearity="relu"))
    add("trunc_normal", init.trunc_normal_(w()))
    add("trunc_normal_shifted", init.trunc_normal_(w(), mean=1.0, std=0.5, a=0.8, b=2.5))
    add("orthogonal_tall", init.orthogonal_(w()))
    add("orthogonal_wide", init.orthogonal_(torch.empty(200, 300), gain=2.0))
    # layers: the weights a new layer starts with
    linear = nn.Linear(200, 300)
    add("linear.weight", linear.weight)
    add("linear.bias", nn.Linear(4, 60000).bias)
    conv = nn.Conv2d(30, 40, 5)
    add("conv2d.weight", conv.weight)
    add("conv2d.bias", nn.Conv2d(3, 60000, 2).bias)
    add("embedding.weight", nn.Embedding(300, 200).weight)
    return c


def activation_cases():
    torch.manual_seed(1)
    F = nn.functional
    c = []
    fn = lambda name, f, x: c.append(case(name, None, [x], call=lambda _, t: f(t)))
    layer = lambda name, made, x: c.append(case(name, made, [x]))
    smooth = lambda: torch.randn(3, 4) * 2
    fn("gelu", F.gelu, smooth())
    fn("gelu_tanh", lambda t: F.gelu(t, approximate="tanh"), smooth())
    fn("gelu_far", F.gelu, torch.tensor([-9.0, -6.0, -4.0, 4.0, 6.0, 9.0, 0.0]))
    fn("leaky_relu", F.leaky_relu, off([0])(3, 4))
    fn("leaky_relu_slope", lambda t: F.leaky_relu(t, 0.2), off([0])(3, 4))
    fn("elu", F.elu, off([0])(3, 4))
    fn("elu_alpha", lambda t: F.elu(t, 0.5), off([0])(3, 4))
    fn("softplus", F.softplus, smooth())
    fn("softplus_beta_threshold", lambda t: F.softplus(t, beta=2.0, threshold=3.0), off([1.5])(3, 4))
    fn("softplus_far", F.softplus, torch.tensor([-30.0, -19.0, 19.0, 21.0, 30.0]))
    fn("mish", F.mish, smooth())
    fn("mish_far", F.mish, torch.tensor([-30.0, -10.0, 10.0, 30.0]))
    fn("hardswish", F.hardswish, off([-3, 3])(4, 5))
    # exactly on the corners, where the slope jumps: PyTorch's choice of slope is recorded
    corners = torch.tensor([-3.0, 0.0, 3.0])
    fn("corners_leaky_relu", F.leaky_relu, corners)
    fn("corners_elu_alpha", lambda t: F.elu(t, 0.5), corners)
    fn("corners_hardswish", F.hardswish, corners)
    fn("corners_softplus_threshold", lambda t: F.softplus(t, beta=1.0, threshold=3.0), corners)
    # the layer classes
    layer("layer_gelu", nn.GELU(), smooth())
    layer("layer_gelu_tanh", nn.GELU(approximate="tanh"), smooth())
    layer("layer_leaky_relu", nn.LeakyReLU(0.1), off([0])(3, 4))
    layer("layer_elu", nn.ELU(1.5), off([0])(3, 4))
    layer("layer_softplus", nn.Softplus(0.5, 4.0), off([8])(3, 4))
    layer("layer_mish", nn.Mish(), smooth())
    layer("layer_hardswish", nn.Hardswish(), off([-3, 3])(3, 4))
    layer("layer_softmax", nn.Softmax(dim=1), torch.randn(2, 5, 3))
    layer("layer_log_softmax", nn.LogSoftmax(dim=-1), torch.randn(2, 5))
    return c


FILES = {"init": init_cases, "activations": activation_cases}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or FILES:
        cases = FILES[name]()
        lines = ",\n".join(json.dumps(one) for one in cases)  # one case per line: a changed case is one changed line
        (OUT / f"{name}.json").write_text('{"torch": "%s", "cases": [\n%s\n]}\n' % (torch.__version__, lines))
        print(f"{name}.json: {len(cases)} cases")
