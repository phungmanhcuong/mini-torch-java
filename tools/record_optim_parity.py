"""Records what real PyTorch does, step by step, for the optimizers (and later the schedules and the data loader):
   the files in src/test/resources/parity/optim/, which the Java tests in src/test/java/minitorch/optim/ replay.

   python tools/record_optim_parity.py        (needs Python with torch; run it after changing a case below)

   The problem is the same for every optimizer: fit y = X w + b by least squares, 8 examples, 3 inputs. PyTorch
   trains it for 12 steps; the weights after every step and the optimizer's state at the end go into the file. The
   Java test starts from the same numbers, finds its own gradients, and must get the same weights at every step."""
import json
import pathlib

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "src/test/resources/parity/optim"
STEPS = 12


def box(t):
    return {"shape": list(t.shape), "data": [float(v) for v in t.detach().reshape(-1).tolist()]}


def problem():
    """The data and the starting weights, the same for every case."""
    torch.manual_seed(11)
    x = torch.randn(8, 3)
    y = x @ torch.tensor([[1.5], [-2.0], [0.5]]) + 0.7 + 0.1 * torch.randn(8, 1)
    return x, y, torch.randn(3, 1) * 0.5, torch.randn(1) * 0.5


def loss_of(x, y, w, b):
    return ((x @ w + b - y) ** 2).mean()


def plain(value):
    """A state or group value as JSON: a tensor of one number is a number, a pair of betas two numbers."""
    if isinstance(value, torch.Tensor):
        return float(value) if value.dim() == 0 else box(value)
    return value


def group_settings(group):
    out = {}
    for name, value in group.items():
        if name == "params" or value is None:
            continue
        if name == "betas":
            out["beta1"], out["beta2"] = (float(v) for v in value)
        else:
            out[name] = plain(value)
    return out


def train(name, make, schedule=None, zero_to_none=True):
    """One case: `make(w, b)` gives the optimizer, `schedule(optimizer)` a learning-rate schedule stepped per step."""
    x, y, w0, b0 = problem()
    w, b = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(b0.clone())
    optimizer = make(w, b)
    scheduler = schedule(optimizer) if schedule else None
    after, losses, lrs = [], [], []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=zero_to_none)
        loss = loss_of(x, y, w, b)
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        losses.append(float(loss))
        after.append([box(w), box(b)])
        lrs.append([float(g["lr"]) for g in optimizer.param_groups])
    saved = optimizer.state_dict()
    state = [{k: plain(v) for k, v in saved["state"].get(i, {}).items()} for i in range(2)]
    return {"name": name, "after": after, "losses": losses, "lrs": lrs, "state": state,
            "param_groups": [group_settings(g) for g in saved["param_groups"]]}


def optimizers():
    o = torch.optim
    c = []
    add = lambda *a, **k: c.append(train(*a, **k))
    add("sgd", lambda w, b: o.SGD([w, b], lr=0.1))
    add("sgd_momentum", lambda w, b: o.SGD([w, b], lr=0.05, momentum=0.9))
    add("sgd_dampening", lambda w, b: o.SGD([w, b], lr=0.05, momentum=0.9, dampening=0.3))
    add("sgd_nesterov", lambda w, b: o.SGD([w, b], lr=0.05, momentum=0.9, nesterov=True))
    add("sgd_nesterov_decay", lambda w, b: o.SGD([w, b], lr=0.05, momentum=0.8, weight_decay=0.05, nesterov=True))
    add("sgd_maximize", lambda w, b: o.SGD([w, b], lr=0.01, momentum=0.5, maximize=True))
    add("sgd_groups", lambda w, b: o.SGD([{"params": [w]}, {"params": [b], "lr": 0.2, "momentum": 0.0}],
                                         lr=0.05, momentum=0.9))
    add("sgd_zeros_kept", lambda w, b: o.SGD([w, b], lr=0.05, momentum=0.9), zero_to_none=False)
    add("adam", lambda w, b: o.Adam([w, b], lr=0.05))
    add("adam_amsgrad", lambda w, b: o.Adam([w, b], lr=0.1, amsgrad=True))
    add("adam_amsgrad_decay", lambda w, b: o.Adam([w, b], lr=0.1, betas=(0.8, 0.9), weight_decay=0.1, amsgrad=True))
    add("adam_maximize", lambda w, b: o.Adam([w, b], lr=0.02, maximize=True))
    add("adam_groups", lambda w, b: o.Adam([{"params": [w], "betas": (0.5, 0.9)},
                                            {"params": [b], "lr": 0.01, "weight_decay": 0.2, "eps": 1e-3}], lr=0.05))
    add("adamw", lambda w, b: o.AdamW([w, b], lr=0.05))
    add("adamw_amsgrad", lambda w, b: o.AdamW([w, b], lr=0.1, weight_decay=0.2, amsgrad=True))
    add("adamw_groups", lambda w, b: o.AdamW([{"params": [w], "weight_decay": 0.0}, {"params": [b], "lr": 0.2}],
                                             lr=0.05, weight_decay=0.3))
    add("rmsprop", lambda w, b: o.RMSprop([w, b], lr=0.05))
    add("rmsprop_momentum", lambda w, b: o.RMSprop([w, b], lr=0.02, alpha=0.9, momentum=0.8))
    add("rmsprop_centered", lambda w, b: o.RMSprop([w, b], lr=0.05, centered=True, weight_decay=0.05))
    add("rmsprop_centered_momentum", lambda w, b: o.RMSprop([w, b], lr=0.02, eps=1e-6, momentum=0.5, centered=True))
    add("adagrad", lambda w, b: o.Adagrad([w, b], lr=0.3))
    add("adagrad_settings", lambda w, b: o.Adagrad([w, b], lr=0.3, lr_decay=0.1, weight_decay=0.05,
                                                   initial_accumulator_value=0.5, eps=1e-6))
    add("adadelta", lambda w, b: o.Adadelta([w, b]))
    add("adadelta_settings", lambda w, b: o.Adadelta([w, b], lr=5.0, rho=0.8, eps=1e-4, weight_decay=0.05))
    add("adamax", lambda w, b: o.Adamax([w, b], lr=0.1))
    add("adamax_settings", lambda w, b: o.Adamax([w, b], lr=0.1, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.1))
    add("nadam", lambda w, b: o.NAdam([w, b], lr=0.1))
    add("nadam_settings", lambda w, b: o.NAdam([w, b], lr=0.1, betas=(0.8, 0.95), eps=1e-6, weight_decay=0.1,
                                               momentum_decay=0.05))
    add("nadam_decoupled", lambda w, b: o.NAdam([w, b], lr=0.1, weight_decay=0.1, decoupled_weight_decay=True))
    add("radam", lambda w, b: o.RAdam([w, b], lr=0.05))
    add("radam_settings", lambda w, b: o.RAdam([w, b], lr=0.05, betas=(0.8, 0.9), eps=1e-6, weight_decay=0.1))
    add("radam_decoupled", lambda w, b: o.RAdam([w, b], lr=0.05, weight_decay=0.1, decoupled_weight_decay=True))
    add("rmsprop_groups", lambda w, b: o.RMSprop([{"params": [w]}, {"params": [b], "lr": 0.1, "centered": True}],
                                                 lr=0.05))
    return c


def write(name, cases, **more):
    names = [case["name"] for case in cases]
    assert len(names) == len(set(names)), "a case name is used twice"
    text = json.dumps({"torch": torch.__version__, **more, "cases": cases}, separators=(",", ":"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text.replace('{"name"', '\n{"name"') + "\n")
    print(f"{(OUT / name).relative_to(ROOT)}: {len(cases)} cases, {len(text):,} bytes")


if __name__ == "__main__":
    x, y, w0, b0 = problem()
    start = {"x": box(x), "y": box(y), "w": box(w0), "b": box(b0), "steps": STEPS}
    write("optimizers.json", optimizers(), problem=start)
