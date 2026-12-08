"""The benchmark in PyTorch: the same pieces of work as benchmarks/java/bench/Bench.java, with the same shapes,
timed the same way (3 seconds of warm-up, then 5 runs of at least 1 second; a run's number is seconds per pass).
   python benchmarks/bench_torch.py THREADS [CASE ...]        prints one line of JSON per case"""
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import digits_torch as D  # noqa: E402  (the digit model and its data, as the tests use them)

RUNS = 5


def measure(name, threads, work):
    warm_until, warm = time.perf_counter() + 3.0, 0
    while time.perf_counter() < warm_until or warm < 3:
        work()
        warm += 1
    runs = []
    for _ in range(RUNS):
        start, passes = time.perf_counter(), 0
        while time.perf_counter() - start < 1.0:
            work()
            passes += 1
        runs.append((time.perf_counter() - start) / passes)
    print(json.dumps({"engine": "PyTorch", "case": name, "threads": threads, "runs": [round(r, 9) for r in runs]}), flush=True)


def backward_of(module, make_loss):
    def work():
        module.zero_grad()
        make_loss().backward()
    return work


def main():
    threads, only = int(sys.argv[1]), sys.argv[2:]
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    cases = {}
    a, b = torch.randn(512, 512), torch.randn(512, 512)
    cases["matmul_512"] = lambda: a @ b
    c, d = torch.randn(2048, 576), torch.randn(576, 576)
    cases["matmul_2048x576"] = lambda: c @ d
    linear, rows = torch.nn.Linear(576, 576), torch.randn(2048, 576)
    cases["linear_forward_backward"] = backward_of(linear, lambda: linear(rows).sum())
    conv, images = torch.nn.Conv2d(16, 32, 3, 1, 1), torch.randn(32, 16, 32, 32)
    cases["conv2d_forward_backward"] = backward_of(conv, lambda: conv(images).sum())
    scores = torch.randn(64, 4096, requires_grad=True)
    weights = torch.randn(64, 4096)
    targets = torch.tensor([i * 61 % 4096 for i in range(64)])

    def on_scores(make_loss, module=None):
        def work():
            scores.grad = None
            if module is not None:
                module.zero_grad()
            make_loss().backward()
        return work

    cases["softmax_forward_backward"] = on_scores(lambda: (scores.softmax(-1) * weights).sum())
    cases["cross_entropy_forward_backward"] = on_scores(lambda: torch.nn.functional.cross_entropy(scores, targets))
    norm = torch.nn.LayerNorm(4096)
    cases["layer_norm_forward_backward"] = on_scores(lambda: (norm(scores) * weights).sum(), norm)
    all_images, all_labels = D.load()
    x, y = all_images[:D.BATCH], all_labels[:D.BATCH]
    net = D.Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)

    def step():
        loss = torch.nn.functional.cross_entropy(net(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    cases["digits_training_step"] = step

    def train():
        fresh = D.Net()
        adam = torch.optim.Adam(fresh.parameters(), lr=0.01)
        for _ in range(5):
            for start in range(0, D.TRAIN, D.BATCH):
                end = min(D.TRAIN, start + D.BATCH)
                loss = torch.nn.functional.cross_entropy(fresh(all_images[start:end]), all_labels[start:end])
                adam.zero_grad()
                loss.backward()
                adam.step()

    cases["digits_training_225_steps"] = train
    for name, work in cases.items():
        if not only or name in only:
            measure(name, threads, work)


if __name__ == "__main__":
    main()
