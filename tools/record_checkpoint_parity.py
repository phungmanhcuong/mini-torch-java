"""Records a training run that stops and resumes through a checkpoint: PyTorch trains the least-squares problem of
   tools/record_optim_parity.py for 5 steps, writes a checkpoint with tools/checkpoint.py (model, optimizer, schedule,
   epoch), and trains 7 steps more. The Java test src/test/java/minitorch/optim/CheckpointParityTest.java loads the
   checkpoint and must get PyTorch's weights at each of the 7 steps.

   python tools/record_checkpoint_parity.py        (needs Python with torch and safetensors)

   The script also resumes in PyTorch from the file and checks that it goes on exactly as the run that never
   stopped, so the format loses nothing."""
import json
import pathlib

import torch

import checkpoint
from record_optim_parity import loss_of, problem

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "src/test/resources/parity/optim"
BEFORE, AFTER = 5, 7

CASES = {
    "adam_steplr": (lambda w, b: torch.optim.Adam([{"params": [w]}, {"params": [b], "lr": 0.1}], lr=0.05,
                                                  weight_decay=0.01, amsgrad=True),
                    lambda o: torch.optim.lr_scheduler.StepLR(o, step_size=2, gamma=0.5)),
    "nadam_onecycle": (lambda w, b: torch.optim.NAdam([w, b], lr=0.1),
                       lambda o: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=0.2, total_steps=12)),
    "sgd_plateau": (lambda w, b: torch.optim.SGD([w, b], lr=0.1, momentum=0.9, nesterov=True),
                    lambda o: torch.optim.lr_scheduler.ReduceLROnPlateau(o, factor=0.5, patience=0)),
}


def run(name, steps, w, b, optimizer, scheduler):
    x, y, _, _ = problem()
    after = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_of(x, y, w, b)
        loss.backward()
        optimizer.step()
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(float(loss.detach()))
        else:
            scheduler.step()
        after.append({"w": w.detach().reshape(-1).tolist(), "b": b.detach().reshape(-1).tolist(),
                      "lr": [g["lr"] for g in optimizer.param_groups]})
    return after


def fresh(name):
    _, _, w0, b0 = problem()
    w, b = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(b0.clone())
    make, schedule = CASES[name]
    optimizer = make(w, b)
    return w, b, optimizer, schedule(optimizer)


def main():
    out = {"torch": torch.__version__, "before": BEFORE, "cases": []}
    for name in CASES:
        w, b, optimizer, scheduler = fresh(name)
        run(name, BEFORE, w, b, optimizer, scheduler)
        file = OUT / f"checkpoint_{name}.safetensors"
        checkpoint.save({"model": {"w": w, "b": b}, "optimizer": checkpoint.optimizer_to_java(optimizer.state_dict()),
                         "scheduler": scheduler.state_dict(), "epoch": BEFORE}, file)
        expected = run(name, AFTER, w, b, optimizer, scheduler)

        w2, b2, optimizer2, scheduler2 = fresh(name)  # resume in PyTorch: must go on exactly the same way
        saved = checkpoint.load(file)
        with torch.no_grad():
            w2.copy_(saved["model"]["w"])
            b2.copy_(saved["model"]["b"])
        optimizer2.load_state_dict(checkpoint.optimizer_from_java(saved["optimizer"]))
        scheduler2.load_state_dict(saved["scheduler"])
        assert run(name, AFTER, w2, b2, optimizer2, scheduler2) == expected, name + ": PyTorch's own resume differs"
        out["cases"].append({"name": name, "after": expected})
    (OUT / "checkpoint.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", len(out["cases"]), "cases to", OUT)


if __name__ == "__main__":
    main()
