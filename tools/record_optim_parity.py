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
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(float(loss.detach()))
        elif scheduler:
            scheduler.step()
        losses.append(float(loss.detach()))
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


# ----- learning-rate schedules (schedulers.json)

EPOCHS = 14
VALUES = [5.0, 4.0, 3.9999, 4.1, 4.2, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 2.0, 2.1, 2.2]  # what ReduceLROnPlateau is told


def momentum_of(group):
    return float(group["betas"][0]) if "betas" in group else float(group.get("momentum", 0.0))


def rates(name, make, optimizer="sgd"):
    """One schedule on an optimizer with two groups (rates 0.1 and 0.05): every group's rate, the schedule's
    get_last_lr() and every group's momentum (or beta1), when made and after each of 14 steps."""
    w, b = torch.nn.Parameter(torch.zeros(3, 1)), torch.nn.Parameter(torch.zeros(1))
    groups = [{"params": [w]}, {"params": [b], "lr": 0.05}]
    opt = torch.optim.SGD(groups, lr=0.1, momentum=0.9) if optimizer == "sgd" else torch.optim.Adam(groups, lr=0.1)
    scheduler = make(opt)
    plateau = isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    lrs, last, momentum = [], [], []

    def note():
        lrs.append([float(g["lr"]) for g in opt.param_groups])
        last.append([float(v) for v in scheduler.get_last_lr()])
        momentum.append([momentum_of(g) for g in opt.param_groups])

    note()
    for epoch in range(EPOCHS):
        opt.step()
        scheduler.step(VALUES[epoch]) if plateau else scheduler.step()
        note()
    return {"name": name, "optimizer": optimizer, "lrs": lrs, "last": last, "momentum": momentum,
            "last_epoch": getattr(scheduler, "last_epoch", None)}


def schedulers():
    s = torch.optim.lr_scheduler
    c = []
    add = lambda *a, **k: c.append(rates(*a, **k))
    add("step", lambda o: s.StepLR(o, step_size=3, gamma=0.5))
    add("multistep", lambda o: s.MultiStepLR(o, milestones=[2, 5, 5, 9], gamma=0.5))
    add("constant", lambda o: s.ConstantLR(o, factor=0.25, total_iters=4))
    add("constant_default", lambda o: s.ConstantLR(o))
    add("linear", lambda o: s.LinearLR(o, start_factor=0.1, end_factor=1.0, total_iters=6))
    add("linear_default", lambda o: s.LinearLR(o))
    add("linear_down", lambda o: s.LinearLR(o, start_factor=1.0, end_factor=0.2, total_iters=20))
    add("exponential", lambda o: s.ExponentialLR(o, gamma=0.9))
    add("cosine", lambda o: s.CosineAnnealingLR(o, T_max=5))
    add("cosine_eta_min", lambda o: s.CosineAnnealingLR(o, T_max=20, eta_min=0.01))
    add("warm_restarts", lambda o: s.CosineAnnealingWarmRestarts(o, T_0=4))
    add("warm_restarts_longer", lambda o: s.CosineAnnealingWarmRestarts(o, T_0=3, T_mult=2, eta_min=0.001))
    add("lambda", lambda o: s.LambdaLR(o, lambda epoch: 0.9 ** epoch))
    add("lambda_per_group", lambda o: s.LambdaLR(o, [lambda epoch: 1.0 / (1 + epoch), lambda epoch: 0.5]))
    add("multiplicative", lambda o: s.MultiplicativeLR(o, lambda epoch: 0.95 if epoch % 2 else 0.5))
    add("polynomial", lambda o: s.PolynomialLR(o, total_iters=6, power=2.0))
    add("polynomial_default", lambda o: s.PolynomialLR(o))
    add("onecycle", lambda o: s.OneCycleLR(o, max_lr=1.0, total_steps=14))
    add("onecycle_adam", lambda o: s.OneCycleLR(o, max_lr=[0.5, 0.2], total_steps=20, pct_start=0.4,
                                                anneal_strategy="linear", base_momentum=0.7, max_momentum=0.9,
                                                div_factor=10.0, final_div_factor=100.0, three_phase=True),
        optimizer="adam")
    add("onecycle_three_phase", lambda o: s.OneCycleLR(o, max_lr=1.0, total_steps=14, three_phase=True))
    add("onecycle_fixed_momentum", lambda o: s.OneCycleLR(o, max_lr=1.0, total_steps=30, cycle_momentum=False),
        optimizer="adam")
    add("plateau", lambda o: s.ReduceLROnPlateau(o, patience=1))
    add("plateau_max", lambda o: s.ReduceLROnPlateau(o, mode="max", factor=0.5, patience=2, threshold=0.5,
                                                    threshold_mode="abs", cooldown=2, min_lr=0.02, eps=1e-8))
    add("plateau_abs", lambda o: s.ReduceLROnPlateau(o, mode="min", factor=0.3, patience=0, threshold=0.01,
                                                    threshold_mode="abs", cooldown=1, min_lr=0.0, eps=0.04))
    add("plateau_max_rel", lambda o: s.ReduceLROnPlateau(o, mode="max", factor=0.5, patience=3))
    add("sequential", lambda o: s.SequentialLR(o, [s.LinearLR(o, start_factor=0.1, total_iters=4),
                                                   s.CosineAnnealingLR(o, T_max=10)], milestones=[4]))
    add("sequential_three", lambda o: s.SequentialLR(o, [s.ConstantLR(o, factor=0.5, total_iters=2),
                                                         s.ExponentialLR(o, gamma=0.8),
                                                         s.StepLR(o, step_size=2, gamma=0.1)], milestones=[3, 8]))
    add("sequential_restarts", lambda o: s.SequentialLR(o, [s.PolynomialLR(o, total_iters=4, power=1.0),
                                                            s.MultiStepLR(o, milestones=[2, 4], gamma=0.5),
                                                            s.LambdaLR(o, lambda epoch: 0.9 ** epoch),
                                                            s.OneCycleLR(o, max_lr=1.0, total_steps=10)],
                                                    milestones=[3, 8, 11]))
    add("chained", lambda o: s.ChainedScheduler([s.LinearLR(o, start_factor=0.2, total_iters=5),
                                                 s.ExponentialLR(o, gamma=0.9)]))
    add("chained_in_sequential", lambda o: s.SequentialLR(
        o, [s.ChainedScheduler([s.ConstantLR(o, factor=0.5, total_iters=3), s.StepLR(o, step_size=2, gamma=0.5)]),
            s.ExponentialLR(o, gamma=0.7)], milestones=[6]))
    o = torch.optim
    train_case = lambda *a, **k: c.append(train(*a, **k))
    train_case("train_sgd_cosine", lambda w, b: o.SGD([w, b], lr=0.1, momentum=0.9),
               schedule=lambda opt: s.CosineAnnealingLR(opt, T_max=12, eta_min=0.001))
    train_case("train_adam_onecycle", lambda w, b: o.Adam([w, b], lr=0.01),
               schedule=lambda opt: s.OneCycleLR(opt, max_lr=0.3, total_steps=12))
    train_case("train_sgd_warmup", lambda w, b: o.SGD([{"params": [w]}, {"params": [b], "lr": 0.2}], lr=0.1,
                                                      momentum=0.8, nesterov=True),
               schedule=lambda opt: s.SequentialLR(opt, [s.LinearLR(opt, start_factor=0.2, total_iters=3),
                                                         s.StepLR(opt, step_size=3, gamma=0.5)], milestones=[3]))
    train_case("train_rmsprop_plateau", lambda w, b: o.RMSprop([w, b], lr=0.3),
               schedule=lambda opt: s.ReduceLROnPlateau(opt, factor=0.5, patience=0))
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
    write("schedulers.json", schedulers(), values=VALUES)
