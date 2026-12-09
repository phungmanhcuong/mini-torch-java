"""Reads and writes the checkpoint files of minitorch (src/main/java/minitorch/io/Checkpoint.java) in Python, so a
   training run can move between PyTorch and the Java library.

   import checkpoint                                    (from this folder, or copy the file)
   checkpoint.save({"model": model.state_dict(),
                    "optimizer": checkpoint.optimizer_to_java(optimizer.state_dict()),
                    "scheduler": scheduler.state_dict(), "epoch": 5}, "run.safetensors")
   saved = checkpoint.load("run.safetensors")
   model.load_state_dict(saved["model"])
   optimizer.load_state_dict(checkpoint.optimizer_from_java(saved["optimizer"]))

   The format: a safetensors file. Each tensor is stored under its path in the tree, the keys joined with "/", as
   32-bit floats. The file's metadata holds "format": "minitorch-checkpoint", "version": "1" and "tree": the tree as
   JSON, a tensor written as {"$tensor": "<its name>"} and an infinite or NaN number as {"$float": "inf"} ("-inf",
   "nan"). Needs torch and safetensors; never runs code from the file."""
import json
import math

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "minitorch-checkpoint"
VERSION = "1"


def save(tree, path):
    """Writes a tree of dicts (text keys), lists, tensors, numbers, bools, text and None."""
    tensors = {}

    def encode(value, at):
        if isinstance(value, dict):
            out = {}
            for key, inner in value.items():
                if not isinstance(key, str) or key.startswith("$"):
                    raise ValueError(f"a key must be text that does not start with $: {key!r} at {at or 'the top'}")
                out[key] = encode(inner, f"{at}/{key}" if at else key)
            return out
        if isinstance(value, (list, tuple)):
            return [encode(inner, f"{at}/{i}" if at else str(i)) for i, inner in enumerate(value)]
        if isinstance(value, torch.Tensor):
            if at in tensors:
                raise ValueError(f"two tensors would have the name {at}")
            tensors[at] = value.detach().to(torch.float32).contiguous().clone()
            return {"$tensor": at}
        if isinstance(value, float) and not math.isfinite(value):
            return {"$float": "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise TypeError(f"cannot save a {type(value).__name__} at {at or 'the top'}")

    text = json.dumps(encode(tree, ""), allow_nan=False, separators=(",", ":"))
    save_file(tensors, path, metadata={"format": FORMAT, "version": VERSION, "tree": text})


def load(path):
    """Reads a checkpoint written by this file or by the Java library."""
    with safe_open(path, "pt") as f:
        notes = f.metadata() or {}
        if notes.get("format") != FORMAT or notes.get("version") != VERSION:
            raise ValueError(f"{path} is not a minitorch checkpoint of version {VERSION}")
        tensors = {name: f.get_tensor(name) for name in f.keys()}

    def decode(value):
        if isinstance(value, dict):
            if set(value) == {"$tensor"}:
                return tensors[value["$tensor"]]
            if set(value) == {"$float"}:
                return float(value["$float"])
            return {key: decode(inner) for key, inner in value.items()}
        if isinstance(value, list):
            return [decode(inner) for inner in value]
        return value

    return decode(json.loads(notes["tree"]))


def optimizer_to_java(state_dict):
    """PyTorch's optimizer.state_dict() in the Java library's layout: "state" a list in the order of the weights,
       counters as plain numbers, "betas" as "beta1" and "beta2", settings that are None left out."""
    positions = [p for group in state_dict["param_groups"] for p in group["params"]]
    state = []
    for p in positions:
        one = {}
        for name, value in state_dict["state"].get(p, {}).items():
            if isinstance(value, torch.Tensor) and value.dim() == 0:
                value = int(value) if name == "step" else float(value)
            one[name] = value
        state.append(one)
    groups = []
    for group in state_dict["param_groups"]:
        one = {}
        for name, value in group.items():
            if name == "betas":
                one["beta1"], one["beta2"] = float(value[0]), float(value[1])
            elif name == "params":
                one[name] = list(range(len(value)))
            elif isinstance(value, torch.Tensor):
                one[name] = float(value)
            elif isinstance(value, (bool, int, float)):
                one[name] = value
        groups.append(one)
    start = 0
    for one in groups:  # positions counted over all groups, as both sides do
        one["params"] = [start + i for i in one["params"]]
        start += len(one["params"])
    return {"state": state, "param_groups": groups}


def optimizer_from_java(saved):
    """The Java library's optimizer state in PyTorch's layout, for optimizer.load_state_dict."""
    state = {}
    for p, one in enumerate(saved["state"]):
        if one:
            state[p] = {name: value if isinstance(value, torch.Tensor) else torch.tensor(float(value))
                        for name, value in one.items()}
    groups = []
    for group in saved["param_groups"]:
        one = {name: value for name, value in group.items() if name not in ("beta1", "beta2")}
        if "beta1" in group:
            one["betas"] = (group["beta1"], group["beta2"])
        groups.append(one)
    return {"state": state, "param_groups": groups}
