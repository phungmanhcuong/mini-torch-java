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
    torch.manual_seed(0)  # each file has its own seed: adding a case to one file leaves the others as they are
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
    add("pow_0_at_zero", [torch.tensor([0.0, 2.0, -3.0])], lambda a: a ** 0.0)
    add("pow_1_at_zero", [torch.tensor([0.0, 2.0, -3.0])], lambda a: a ** 1.0)
    add("pow_2_at_zero", [torch.tensor([0.0, 2.0, -3.0])], lambda a: a ** 2.0)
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
    add("silu", [randn(3, 4)], torch.nn.functional.silu)
    add("silu_big", [torch.tensor([-30.0, -5.0, 0.0, 5.0, 30.0])], torch.nn.functional.silu)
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
    add("matmul_no_columns", [torch.zeros(3, 0), torch.zeros(0, 4)], lambda a, b: a @ b)
    add("matmul_no_columns_3d", [torch.zeros(2, 3, 0), torch.zeros(0, 4)], lambda a, b: a @ b)
    add("matmul_no_columns_batch", [torch.zeros(2, 3, 0), torch.zeros(2, 0, 4)], lambda a, b: a @ b)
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
    # one number (shape ()): 0 and -1 name its only "axis"
    add("one_number_sum_0", [randn(())], lambda a: a.sum(0))
    add("one_number_mean_last_keep", [randn(())], lambda a: a.mean(-1, keepdim=True))
    add("one_number_max_0", [randn(())], lambda a: a.max(0).values)
    add("one_number_softmax", [randn(())], lambda a: a.softmax(0))
    add("one_number_log_softmax", [randn(())], lambda a: a.log_softmax(-1))
    add("one_number_squeeze", [randn(())], lambda a: a.squeeze(0))
    add("one_number_t", [randn(())], lambda a: a.t())
    add("one_axis_t", [randn(3)], lambda a: a.t())
    add("squeeze_all", [randn(1, 3, 1)], lambda a: a.squeeze())
    add("sum_1", [randn(2, 3)], lambda a: a.sum(1))
    add("mean_1", [randn(2, 3)], lambda a: a.mean(1))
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


# ----- layers and losses (expected/nn.json)

class Cnn(torch.nn.Module):
    """The model of the digits example, on tiny images: the names of its weights must come out the same in Java."""
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 4, 3, padding=1)
        self.bn1 = torch.nn.BatchNorm2d(4)
        self.pool = torch.nn.MaxPool2d(2)
        self.conv2 = torch.nn.Conv2d(4, 6, 3, padding=1)
        self.fc = torch.nn.Linear(6 * 2 * 2, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.conv2(x)))
        return self.fc(x.flatten(1))


def shaken(layer):
    """Random numbers in every weight and buffer, so that no test passes because something is still 0 or 1."""
    with torch.no_grad():
        for name, value in layer.state_dict().items():
            if name.endswith("running_var"):
                value.copy_(torch.rand(value.shape) + 0.5)
            elif not name.endswith("num_batches_tracked"):
                value.copy_(torch.randn(value.shape))
    return layer


def record_layer(name, layer, inputs, call=None, ints=None, ints_shape=None):
    """One layer case: its weights before, the inputs, the result, all gradients, and its weights and buffers after."""
    state = {k: box(v) for k, v in layer.state_dict().items()} if layer is not None else {}
    leaves = [t.clone().requires_grad_(True) for t in inputs]
    out = call(layer, *leaves) if call else layer(*leaves)
    weights = torch.randn(out.shape)
    (out * weights).sum().backward()
    case = {"name": name, "state": state, "inputs": [box(t) for t in inputs], "out": box(out), "weights": box(weights),
            "grads": [box(t.grad) for t in leaves]}
    if layer is not None:
        case["param_grads"] = {k: box(v.grad) for k, v in layer.named_parameters()}
        case["state_after"] = {k: box(v) for k, v in layer.state_dict().items()}
    if ints is not None:
        case["ints"] = ints
        case["ints_shape"] = ints_shape if ints_shape is not None else [len(ints)]
    return case


def layers():
    torch.manual_seed(1)
    nn, F = torch.nn, torch.nn.functional
    c = []
    add = lambda *a, **k: c.append(record_layer(*a, **k))
    add("linear", nn.Linear(4, 3), [randn(2, 4)])
    add("linear_3d", nn.Linear(4, 3), [randn(2, 5, 4)])
    add("linear_no_bias", nn.Linear(4, 3, bias=False), [randn(2, 4)])
    ids = [1, 0, 5, 5, 5, 2]
    add("embedding", nn.Embedding(6, 3), [], call=lambda layer: layer(torch.tensor(ids).reshape(2, 3)), ints=ids, ints_shape=[2, 3])
    add("layer_norm", shaken(nn.LayerNorm(8)), [randn(2, 3, 8)])
    add("rms_norm", shaken(nn.RMSNorm(8, eps=1e-5)), [randn(2, 3, 8)])
    add("rms_norm_tiny_numbers", shaken(nn.RMSNorm(4, eps=1e-5)), [randn(3, 4) * 1e-3])
    add("conv_3x3_pad_1", nn.Conv2d(3, 4, 3, padding=1), [randn(2, 3, 5, 6)])
    add("conv_stride_2", nn.Conv2d(2, 3, 3, stride=2, padding=1), [randn(2, 2, 7, 8)])
    add("conv_no_padding", nn.Conv2d(1, 2, 3), [randn(1, 1, 5, 5)])
    add("conv_1x1", nn.Conv2d(3, 2, 1), [randn(2, 3, 4, 4)])
    add("conv_5x5_pad_2", nn.Conv2d(2, 2, 5, padding=2), [randn(1, 2, 6, 6)])
    add("conv_2x3_no_bias", nn.Conv2d(2, 3, (2, 3), bias=False), [randn(2, 2, 4, 5)])
    add("conv_stride_3", nn.Conv2d(1, 1, 2, stride=3), [randn(1, 1, 8, 8)])
    add("max_pool_2", nn.MaxPool2d(2), [randn(2, 3, 6, 6)])
    add("max_pool_2_odd", nn.MaxPool2d(2), [randn(1, 2, 7, 5)])
    add("max_pool_3_stride_2_pad_1", nn.MaxPool2d(3, 2, 1), [randn(1, 2, 7, 7)])
    add("max_pool_2_stride_1", nn.MaxPool2d(2, 1), [randn(1, 1, 4, 4)])
    add("max_pool_negative_pad", nn.MaxPool2d(2, 2, 1), [-positive(1, 1, 4, 4)])
    add("max_pool_ties", nn.MaxPool2d(2), [torch.tensor([[[[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.5, 1.0], [2.0, 3.0, 0.0, 0.0], [3.0, 3.0, 0.0, 0.0]]]])])
    add("batch_norm_train", shaken(nn.BatchNorm2d(3)), [randn(4, 3, 2, 2)])
    add("batch_norm_train_twice", shaken(nn.BatchNorm2d(3)), [randn(4, 3, 2, 2)], call=lambda layer, x: (layer(x), layer(x * 2 + 1))[1])
    add("batch_norm_eval", shaken(nn.BatchNorm2d(3)).eval(), [randn(4, 3, 2, 2)])
    add("batch_norm_one_image", shaken(nn.BatchNorm2d(2)), [randn(1, 2, 3, 3)])
    add("sequential", nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3)), [randn(5, 4)])
    add("cnn_train", shaken(Cnn()), [randn(4, 1, 8, 8)])
    add("cnn_eval", shaken(Cnn()).eval(), [randn(4, 1, 8, 8)])
    targets = [1, 0, 4, 4]
    add("cross_entropy", None, [randn(4, 5)], call=lambda _, x: F.cross_entropy(x, torch.tensor(targets)), ints=targets)
    some = [1, -100, 3, -100]
    add("cross_entropy_ignore", None, [randn(4, 5)], call=lambda _, x: F.cross_entropy(x, torch.tensor(some)), ints=some)
    add("cross_entropy_big", None, [randn(4, 5) * 100], call=lambda _, x: F.cross_entropy(x, torch.tensor(targets)), ints=targets)
    add("mse_loss", None, [randn(2, 3), randn(2, 3)], call=lambda _, a, b: F.mse_loss(a, b))
    return c


# ----- optimizers (expected/optim.json)

def record_optimizer(name, make, skip=None, scale=1.0):
    """5 steps on fixed gradients: the weights after each step. `skip` = (step, weight): no gradient there."""
    params = [torch.nn.Parameter(randn(3, 2)), torch.nn.Parameter(randn(4))]
    start = [box(p) for p in params]
    opt = make(params)
    grads, after = [], []
    for step in range(5):
        opt.zero_grad()
        row = []
        for i, p in enumerate(params):
            if skip == (step, i):
                p.grad = None
                row.append(None)
            else:
                p.grad = randn(*p.shape) * scale
                row.append(box(p.grad))
        opt.step()
        grads.append(row)
        after.append([box(p) for p in params])
    return {"name": name, "params": start, "grads": grads, "after": after}


def optimizers():
    torch.manual_seed(2)
    o = torch.optim
    c = []
    add = lambda *a, **k: c.append(record_optimizer(*a, **k))
    add("sgd", lambda p: o.SGD(p, lr=0.1))
    add("sgd_momentum", lambda p: o.SGD(p, lr=0.1, momentum=0.9))
    add("sgd_decay", lambda p: o.SGD(p, lr=0.1, weight_decay=0.1))
    add("sgd_momentum_decay", lambda p: o.SGD(p, lr=0.05, momentum=0.9, weight_decay=0.01))
    add("sgd_momentum_skip", lambda p: o.SGD(p, lr=0.1, momentum=0.9), skip=(0, 1))
    add("adam", lambda p: o.Adam(p, lr=1e-3))
    add("adam_big_lr", lambda p: o.Adam(p, lr=0.1))
    add("adam_decay", lambda p: o.Adam(p, lr=0.01, weight_decay=0.1))
    add("adam_betas_eps", lambda p: o.Adam(p, lr=0.01, betas=(0.8, 0.9), eps=1e-6))
    add("adam_tiny_gradients", lambda p: o.Adam(p, lr=0.01), scale=1e-8)
    add("adam_skip", lambda p: o.Adam(p, lr=0.01), skip=(2, 1))
    add("adamw", lambda p: o.AdamW(p, lr=1e-3))
    add("adamw_decay", lambda p: o.AdamW(p, lr=0.01, weight_decay=0.5))
    add("adamw_no_decay", lambda p: o.AdamW(p, lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0))
    for name, scale, max_norm, skip in (("clip_long", 1.0, 1.0, False), ("clip_short", 0.01, 1.0, False),
                                        ("clip_long_half", 3.0, 0.5, False), ("clip_one_without", 1.0, 1.0, True)):
        params = [torch.nn.Parameter(randn(3, 2)), torch.nn.Parameter(randn(4))]
        for i, p in enumerate(params):
            p.grad = None if (skip and i == 1) else randn(*p.shape) * scale
        before = [None if p.grad is None else box(p.grad) for p in params]
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
        c.append({"name": name, "grads": before, "max_norm": max_norm, "norm": float(norm),
                  "after": [None if p.grad is None else box(p.grad) for p in params]})
    opt = o.SGD([torch.nn.Parameter(randn(2))], lr=0.1)
    schedule = o.lr_scheduler.StepLR(opt, step_size=3, gamma=0.1)
    lrs = []
    for _ in range(8):
        opt.step()
        schedule.step()
        lrs.append(opt.param_groups[0]["lr"])
    c.append({"name": "step_lr", "lrs": lrs})
    return c


def write(name, cases):
    names = [case["name"] for case in cases]
    assert len(names) == len(set(names)), "a case name is used twice"
    text = json.dumps({"torch": torch.__version__, "cases": cases}, separators=(",", ":"))
    (ROOT / "expected" / name).write_text(text.replace('{"name"', '\n{"name"') + "\n")
    print(f"expected/{name}: {len(cases)} cases, {len(text):,} bytes")


if __name__ == "__main__":
    write("ops.json", operations())
    write("nn.json", layers())
    write("optim.json", optimizers())
