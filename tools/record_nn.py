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


FILES = {"init": init_cases}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or FILES:
        cases = FILES[name]()
        (OUT / f"{name}.json").write_text(json.dumps({"torch": torch.__version__, "cases": cases}, indent=1) + "\n")
        print(f"{name}.json: {len(cases)} cases")
