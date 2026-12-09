"""Shared by the tools/record_*_fixtures.py scripts: runs small cases in real PyTorch and writes what it gives as
JSON under src/test/resources/fixtures/. The Java tests (src/test/java/minitorch/Fixtures.java) read those files,
so the tests themselves need no Python.

A case is a small calculation: inputs -> one or more results. To get gradients that are not all 1, the "loss" of a
case is the sum over the floating-point results of sum(result * weights), with random weights that the file
records too. A case recorded with both() is written twice from the same numbers: as name@float64 and name@float32."""
import json
import math
import pathlib

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NAMES = {torch.float32: "float32", torch.float64: "float64", torch.int64: "int64", torch.bool: "bool"}


def number(value, floating):
    if not floating:
        return int(value)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return float(value)


def box(t):
    """A tensor as plain JSON: its kind, its shape and its numbers, row after row."""
    t = t.detach()
    floating = t.is_floating_point()
    return {"dtype": NAMES[t.dtype], "shape": list(t.shape),
            "data": [number(x, floating) for x in t.reshape(-1).tolist()]}


class Recorder:
    def __init__(self, seed):
        torch.manual_seed(seed)
        self.cases = []

    def one(self, name, fn, inputs, nudge=True):
        """One case from these inputs (tensors of any kind). nudge=False: the inputs sit on a corner of the
        function, where a small nudge cannot measure the slope."""
        leaves = [t.clone().requires_grad_(True) if t.is_floating_point() else t.clone() for t in inputs]
        outs = fn(*leaves)
        outs = list(outs) if isinstance(outs, (tuple, list)) else [outs]
        weights = [torch.randn(o.shape, dtype=torch.float64).to(o.dtype) if o.requires_grad else None for o in outs]
        case = {"name": name, "inputs": [box(t) for t in inputs], "outs": [box(o) for o in outs]}
        if any(w is not None for w in weights):
            sum((o * w).sum().double() for o, w in zip(outs, weights) if w is not None).backward()
            case["weights"] = [None if w is None else box(w) for w in weights]
            case["grads"] = [None if not t.requires_grad else box(t.grad if t.grad is not None else torch.zeros_like(t))
                             for t in leaves]
            case["nudge"] = nudge
        self.cases.append(case)

    def both(self, name, fn, inputs, nudge=True):
        """The case in 64-bit and in 32-bit floats: the floating-point inputs are given in 64 bits."""
        self.one(name + "@float64", fn, inputs, nudge)
        self.one(name + "@float32", fn, [t.float() if t.is_floating_point() else t for t in inputs], nudge)

    def write(self, file):
        path = ROOT / "src/test/resources/fixtures" / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"torch": torch.__version__.split("+")[0], "cases": self.cases}, indent=None,
                                   separators=(",", ":")).replace('},{"name"', '},\n{"name"') + "\n")
        print(f"{path.relative_to(ROOT)}: {len(self.cases)} cases")


def randn(*shape):
    return torch.randn(*shape, dtype=torch.float64)


def positive(*shape):
    """Numbers from 0.5 to 1.5, for log, sqrt and dividing."""
    return torch.rand(*shape, dtype=torch.float64) + 0.5


def off_zero(*shape):
    """Numbers at least 0.1 away from 0, for the operations with a corner at 0 (relu, abs)."""
    t = randn(*shape)
    return torch.where(t >= 0, t + 0.1, t - 0.1)


def ints(*shape, low=-5, high=6):
    return torch.randint(low, high, shape)


def bools(*shape):
    return torch.rand(*shape) < 0.5
