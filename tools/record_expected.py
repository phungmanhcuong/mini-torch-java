"""Runs every test case in real PyTorch and writes what it gives to expected/*.json. The Java tests read those files.
   python3 tools/record_expected.py            (needs torch; the files are in the repo, so the tests do not)

   A case is a small calculation: inputs -> out. To get gradients that are not all 1, the "loss" of a case is
   sum(out * weights), with random weights that the file records too."""
import json, pathlib, sys
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
torch.manual_seed(0)
torch.set_default_dtype(torch.float32)


def box(t):
    """A tensor as plain JSON: its shape and its numbers, row after row."""
    t = t.detach().to(torch.float32)
    return {"shape": list(t.shape), "data": [float(x) for x in t.reshape(-1)]}


def randn(*shape):
    return torch.randn(*shape)


def positive(*shape):
    """Numbers from 0.5 to 1.5, for log, sqrt and dividing."""
    return torch.rand(*shape) + 0.5


def off_zero(*shape):
    """Numbers at least 0.1 away from 0, for the operations with a corner at 0 (relu, abs)."""
    t = torch.randn(*shape)
    return torch.where(t >= 0, t + 0.1, t - 0.1)


def record(name, inputs, fn, ints=None):
    """One case: the inputs, the result, random weights for the result, and each input's gradient."""
    leaves = [t.clone().requires_grad_(True) for t in inputs]
    out = fn(*leaves)
    weights = torch.randn(out.shape)
    (out * weights).sum().backward()
    case = {"name": name, "inputs": [box(t) for t in inputs], "out": box(out), "weights": box(weights),
            "grads": [box(t.grad if t.grad is not None else torch.zeros_like(t)) for t in leaves]}
    if ints is not None:
        case["ints"] = ints
    return case


def operations():
    c = []
    add = lambda name, inputs, fn: c.append(record(name, inputs, fn))
    # two tensors, with broadcasting
    add("add", [randn(2, 3), randn(2, 3)], lambda a, b: a + b)
    add("add_broadcast_row", [randn(2, 3), randn(3)], lambda a, b: a + b)
    add("add_broadcast_both", [randn(2, 1, 3), randn(4, 1)], lambda a, b: a + b)
    add("add_one_number_tensor", [randn(2, 3), randn(())], lambda a, b: a + b)
    add("sub_broadcast", [randn(3, 1), randn(1, 4)], lambda a, b: a - b)
    add("mul_broadcast", [randn(2, 3, 4), randn(3, 1)], lambda a, b: a * b)
    add("div_broadcast", [randn(2, 3), positive(3)], lambda a, b: a / b)
    add("used_twice", [randn(2, 3)], lambda a: a * a + a)
    # a tensor and a plain number
    add("add_number", [randn(2, 3)], lambda a: a + 1.5)
    add("sub_number", [randn(2, 3)], lambda a: a - 0.25)
    add("mul_number", [randn(2, 3)], lambda a: a * -2.5)
    add("div_number", [randn(2, 3)], lambda a: a / 4.0)
    # one tensor, number by number
    add("neg", [randn(2, 3)], lambda a: -a)
    add("pow_2", [randn(2, 3)], lambda a: a ** 2)
    add("pow_3", [randn(2, 3)], lambda a: a ** 3)
    add("pow_half", [positive(2, 3)], lambda a: a ** 0.5)
    add("pow_minus_1", [positive(2, 3)], lambda a: a ** -1.0)
    add("exp", [randn(2, 3)], torch.exp)
    add("log", [positive(2, 3)], torch.log)
    add("sqrt", [positive(2, 3)], torch.sqrt)
    add("abs", [off_zero(2, 3)], torch.abs)
    add("relu", [off_zero(3, 4)], torch.relu)
    add("relu_at_zero", [torch.tensor([-1.0, 0.0, 2.0])], torch.relu)
    add("abs_at_zero", [torch.tensor([-1.0, 0.0, 2.0])], torch.abs)
    add("tanh", [randn(2, 3)], torch.tanh)
    add("sigmoid", [randn(2, 3)], torch.sigmoid)
    add("sigmoid_big", [torch.tensor([-30.0, -5.0, 0.0, 5.0, 30.0])], torch.sigmoid)
    # the matrix product
    add("matmul_2d", [randn(3, 4), randn(4, 5)], lambda a, b: a @ b)
    add("matmul_batch", [randn(2, 3, 4), randn(2, 4, 5)], lambda a, b: a @ b)
    add("matmul_batch_right_2d", [randn(2, 3, 4), randn(4, 5)], lambda a, b: a @ b)
    add("matmul_4d_right_2d", [randn(2, 2, 3, 4), randn(4, 5)], lambda a, b: a @ b)
    add("matmul_broadcast_left", [randn(3, 4), randn(2, 4, 5)], lambda a, b: a @ b)
    add("matmul_broadcast_batch", [randn(2, 1, 3, 4), randn(5, 4, 2)], lambda a, b: a @ b)
    add("matmul_1d_1d", [randn(4), randn(4)], lambda a, b: a @ b)
    add("matmul_2d_1d", [randn(3, 4), randn(4)], lambda a, b: a @ b)
    add("matmul_1d_2d", [randn(3), randn(3, 4)], lambda a, b: a @ b)
    add("matmul_1d_3d", [randn(3), randn(2, 3, 4)], lambda a, b: a @ b)
    add("matmul_3d_1d", [randn(2, 3, 4), randn(4)], lambda a, b: a @ b)
    add("matmul_same_twice", [randn(3, 3)], lambda a: a @ a)
    # shape
    add("reshape", [randn(2, 6)], lambda a: a.reshape(3, 4))
    add("reshape_minus_1", [randn(2, 6)], lambda a: a.reshape(4, -1))
    add("flatten", [randn(2, 3, 4)], lambda a: a.flatten())
    add("flatten_1", [randn(2, 3, 4)], lambda a: a.flatten(1))
    add("unsqueeze_0", [randn(2, 3)], lambda a: a.unsqueeze(0))
    add("unsqueeze_1", [randn(2, 3)], lambda a: a.unsqueeze(1))
    add("unsqueeze_last", [randn(2, 3)], lambda a: a.unsqueeze(-1))
    add("squeeze", [randn(2, 1, 3)], lambda a: a.squeeze(1))
    add("squeeze_nothing", [randn(2, 1, 3)], lambda a: a.squeeze(0))
    add("transpose_2d", [randn(2, 3)], lambda a: a.transpose(0, 1))
    add("transpose_3d", [randn(2, 3, 4)], lambda a: a.transpose(1, 2))
    add("transpose_negative", [randn(2, 3, 4)], lambda a: a.transpose(-1, -3))
    add("t", [randn(2, 3)], lambda a: a.t())
    add("permute_3d", [randn(2, 3, 4)], lambda a: a.permute(2, 0, 1))
    add("permute_4d", [randn(2, 3, 4, 5)], lambda a: a.permute(0, 3, 1, 2))
    add("slice_0", [randn(4, 3)], lambda a: a[1:3])
    add("slice_1", [randn(2, 5)], lambda a: a[:, 1:4])
    add("slice_mid_3d", [randn(2, 4, 3)], lambda a: a[:, 2:4, :])
    add("slice_last", [randn(2, 3, 4)], lambda a: a[..., 0:2])
    add("index_select_0", [randn(3, 4)], lambda a: a[torch.tensor([2, 0, 2])])
    add("index_select_1", [randn(2, 3)], lambda a: a.index_select(1, torch.tensor([1, 1, 0, 2])))
    add("index_select_mid_3d", [randn(2, 3, 2)], lambda a: a.index_select(1, torch.tensor([2, 2])))
    add("cat_0", [randn(2, 3), randn(1, 3)], lambda a, b: torch.cat([a, b], 0))
    add("cat_1", [randn(2, 3), randn(2, 2), randn(2, 1)], lambda a, b, d: torch.cat([a, b, d], 1))
    add("cat_last_3d", [randn(2, 2, 3), randn(2, 2, 1)], lambda a, b: torch.cat([a, b], -1))
    add("cat_same_twice", [randn(2, 3)], lambda a: torch.cat([a, a], 0))
    add("stack_0", [randn(2, 3), randn(2, 3)], lambda a, b: torch.stack([a, b], 0))
    add("stack_1", [randn(2, 3), randn(2, 3), randn(2, 3)], lambda a, b, d: torch.stack([a, b, d], 1))
    add("stack_last", [randn(2, 3), randn(2, 3)], lambda a, b: torch.stack([a, b], -1))
    # adding up
    add("sum_all", [randn(2, 3)], lambda a: a.sum())
    add("sum_0", [randn(2, 3)], lambda a: a.sum(0))
    add("sum_1_keep", [randn(2, 3)], lambda a: a.sum(1, keepdim=True))
    add("sum_last_3d", [randn(2, 3, 4)], lambda a: a.sum(-1))
    add("sum_mid_3d", [randn(2, 3, 4)], lambda a: a.sum(1))
    add("mean_all", [randn(2, 3)], lambda a: a.mean())
    add("mean_0", [randn(2, 3)], lambda a: a.mean(0))
    add("mean_last_keep", [randn(2, 3, 4)], lambda a: a.mean(-1, keepdim=True))
    # the biggest number
    add("max_all", [randn(3, 4)], lambda a: a.max())
    add("max_all_ties", [torch.tensor([[1.0, 5.0, 5.0], [5.0, 2.0, 5.0]])], lambda a: a.max())
    add("max_1", [randn(3, 4)], lambda a: a.max(1).values)
    add("max_0_keep", [randn(3, 4)], lambda a: a.max(0, keepdim=True).values)
    add("max_mid_3d", [randn(2, 3, 4)], lambda a: a.max(1).values)
    # scores to probabilities
    add("softmax_last", [randn(2, 5)], lambda a: a.softmax(-1))
    add("softmax_0", [randn(3, 2)], lambda a: a.softmax(0))
    add("softmax_mid_3d", [randn(2, 3, 4)], lambda a: a.softmax(1))
    add("softmax_big", [randn(2, 5) * 100], lambda a: a.softmax(-1))
    add("log_softmax_last", [randn(2, 5)], lambda a: a.log_softmax(-1))
    add("log_softmax_mid_3d", [randn(2, 3, 4)], lambda a: a.log_softmax(1))
    add("log_softmax_big", [randn(2, 5) * 100], lambda a: a.log_softmax(-1))
    # several operations in a row
    add("chain", [randn(3, 4), randn(4, 2), randn(2)], lambda a, b, d: ((a @ b).tanh() * d + a.sum(1, keepdim=True)).exp().mean(0))
    # whole numbers out: the place of the biggest number
    x = randn(3, 4)
    c.append({"name": "argmax_all", "inputs": [box(x)], "ints": [int(x.argmax())]})
    c.append({"name": "argmax_last", "inputs": [box(x)], "ints": [int(i) for i in x.argmax(-1)]})
    c.append({"name": "argmax_0", "inputs": [box(x)], "ints": [int(i) for i in x.argmax(0)]})
    y = randn(2, 3, 4)
    c.append({"name": "argmax_mid_3d", "inputs": [box(y)], "ints": [int(i) for i in y.argmax(1).reshape(-1)]})
    return c


def write(name, cases):
    names = [case["name"] for case in cases]
    assert len(names) == len(set(names)), "a case name is used twice"
    text = json.dumps({"torch": torch.__version__, "cases": cases}, separators=(",", ":"))
    (ROOT / "expected" / name).write_text(text.replace('{"name"', '\n{"name"') + "\n")
    print(f"expected/{name}: {len(cases)} cases, {len(text):,} bytes")


if __name__ == "__main__":
    write("ops.json", operations())
