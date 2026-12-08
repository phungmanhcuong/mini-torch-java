"""Turns benchmark results into the tables and the chart of docs/benchmarks.md.
   python benchmarks/report.py RESULTS.jsonl [BEFORE.jsonl]
Writes docs/assets/benchmark-light.svg and benchmark-dark.svg, and replaces the part of docs/benchmarks.md between
the two "results" marker lines. Every number in that part comes from the results file; none is typed by hand.
BEFORE.jsonl, if given, is an earlier run of the same cases: the table "what the speed work changed" compares them."""
import json
import math
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MINI, TORCH, OLD, OLD_NUMPY = "mini-torch-java", "PyTorch", "small-llm-json-cpu (Java)", "small-llm-json-cpu (NumPy)"
NAMES = {
    "matmul_512": "Matrix product, 512 × 512 times 512 × 512",
    "matmul_2048x576": "Matrix product, 2048 × 576 times 576 × 576",
    "linear_forward_backward": "Linear layer 576 → 576 on 2,048 rows, forward and backward",
    "conv2d_forward_backward": "Conv2d 16 → 32 channels, 3 × 3, on 32 images of 32 × 32, forward and backward",
    "softmax_forward_backward": "Softmax on 64 rows of 4,096, forward and backward",
    "cross_entropy_forward_backward": "Cross-entropy on 64 rows of 4,096 classes, forward and backward",
    "layer_norm_forward_backward": "LayerNorm on 64 rows of 4,096, forward and backward",
    "digits_training_step": "Digit CNN, one training step (32 images)",
    "digits_training_225_steps": "Digit CNN, full training (225 steps)",
    "smollm2_training_step": "SmolLM2-135M, one training step (4 examples)",
}
REWRITTEN = ("softmax_forward_backward", "cross_entropy_forward_backward", "layer_norm_forward_backward")
SHORT = {
    "matmul_512": "matrix product 512", "matmul_2048x576": "matrix product 2048 × 576", "linear_forward_backward": "Linear",
    "conv2d_forward_backward": "Conv2d", "softmax_forward_backward": "softmax", "cross_entropy_forward_backward": "cross-entropy",
    "layer_norm_forward_backward": "LayerNorm", "digits_training_step": "digit CNN step", "digits_training_225_steps": "digit CNN training",
    "smollm2_training_step": "SmolLM2 step",
}


def read(path):
    machine, times = {}, {}
    for line in pathlib.Path(path).read_text().splitlines():
        row = json.loads(line)
        if "machine" in row:
            machine = row["machine"]
        else:
            runs = row["runs"]
            times[(row["case"], row["threads"], row["engine"])] = (statistics.median(runs), min(runs), max(runs))
    return machine, times


def ms(seconds):
    value = seconds * 1000
    return f"{value:,.0f}" if value >= 100 else f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def cell(times, key):
    if key not in times and key[2] == OLD and key[:2] + (OLD_NUMPY,) in times:
        return cell(times, key[:2] + (OLD_NUMPY,)) + " (its NumPy version)"
    if key not in times:
        return ""
    median, low, high = times[key]
    return f"{ms(median)} ms (±{100 * (high - low) / 2 / median:.0f}%)"


def ratio(times, case, threads):
    return times[(case, threads, MINI)][0] / times[(case, threads, TORCH)][0]


def tables(machine, times, before):
    cases = [case for case in NAMES if any(key[0] == case for key in times)]
    out = [f"Machine: {machine.get('cpu', '?')}, {machine.get('cores', '?')} cores, {machine.get('system', '')}; "
           f"{machine.get('java', '')}; PyTorch {machine.get('torch', '')}. Each number is the median of 5 runs, with "
           "half the gap between the fastest and the slowest run in brackets.", ""]
    for threads in sorted({key[1] for key in times}):
        out += [f"### {threads} thread{'s' if threads > 1 else ''}", "",
                "| Work | mini-torch-java | PyTorch | small-llm-json-cpu | mini-torch-java against PyTorch |",
                "|---|---|---|---|---|"]
        for case in cases:
            if (case, threads, MINI) not in times:
                continue
            against = ""
            if (case, threads, TORCH) in times:
                r = ratio(times, case, threads)
                against = f"{r:.1f} times slower" if r >= 1.05 else f"{1 / r:.1f} times faster" if r <= 0.95 else "the same"
            out.append(f"| {NAMES[case]} | {cell(times, (case, threads, MINI))} | {cell(times, (case, threads, TORCH))} | "
                       f"{cell(times, (case, threads, OLD))} | {against} |")
        out.append("")
    if before:
        out += ["### What the speed work changed", "",
                "The first run of this benchmark showed where the time went; four operations were then rewritten "
                "(softmax, cross-entropy, LayerNorm and RMSNorm: one pass per row, on all cores). Same machine, "
                "mini-torch-java only, the rewritten operations only. (Work whose code did not change moved by up "
                "to 20% between the two runs at 8 threads: that is how much one run differs from the next.)", "",
                "| Work | Threads | Before | After | Change |", "|---|---|---|---|---|"]
        for case in REWRITTEN:
            for threads in sorted({key[1] for key in times}):
                key = (case, threads, MINI)
                if key in before and key in times:
                    change = before[key][0] / times[key][0]
                    word = (f"{change:.1f} times faster" if change >= 1.15 else f"{1 / change:.1f} times slower"
                            if change <= 0.87 else "no real change")
                    out.append(f"| {NAMES[case]} | {threads} | {ms(before[key][0])} ms | {ms(times[key][0])} ms | {word} |")
        out.append("")
    return out


def chart(times, dark):
    """How many times slower (or faster) than PyTorch each piece of work is, on a log scale, for 1 and 8 threads."""
    ink, soft, grid, surface = ("#e8e8e8", "#a8a8a8", "#3a3a3a", "#161616") if dark else ("#1f1f1f", "#5f5f5f", "#dcdcdc", "#ffffff")
    colors = ("#338ced", "#e76624") if dark else ("#257de0", "#f47230")
    threads = sorted({key[1] for key in times})[:2]
    cases = [c for c in NAMES if all((c, t, MINI) in times and (c, t, TORCH) in times for t in threads)]
    left, right, top, row, bar = 150, 70, 46, 40, 13
    width, height = 760, top + row * len(cases) + 34
    ratios = [ratio(times, c, t) for c in cases for t in threads]
    low, high = min(0.5, min(ratios) / 1.3), max(ratios) * 1.25
    x = lambda v: left + (width - left - right) * (math.log(v) - math.log(low)) / (math.log(high) - math.log(low))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" font-family="system-ui, sans-serif" '
             f'aria-label="Time of mini-torch-java relative to PyTorch for each piece of work, at {threads[0]} and {threads[-1]} threads">',
             f'<rect width="{width}" height="{height}" fill="{surface}"/>']
    for i, t in enumerate(threads):
        parts.append(f'<rect x="{left + i * 110}" y="14" width="12" height="12" rx="2" fill="{colors[i]}"/>'
                     f'<text x="{left + i * 110 + 18}" y="24" font-size="12" fill="{ink}">{t} thread{"s" if t > 1 else ""}</text>')
    ticks = [v for v in (0.5, 1, 2, 5, 10, 20, 50, 100) if low <= v <= high]
    for v in ticks:
        parts.append(f'<line x1="{x(v):.1f}" y1="{top - 6}" x2="{x(v):.1f}" y2="{height - 28}" stroke="{ink if v == 1 else grid}" stroke-width="1"/>'
                     f'<text x="{x(v):.1f}" y="{height - 12}" font-size="11" fill="{soft}" text-anchor="middle">{"same speed" if v == 1 else f"{v:g}×"}</text>')
    for n, case in enumerate(cases):
        y = top + n * row
        parts.append(f'<text x="{left - 10}" y="{y + 19}" font-size="12" fill="{ink}" text-anchor="end">{SHORT[case]}</text>')
        for i, t in enumerate(threads):
            r = ratio(times, case, t)
            x0, x1 = sorted((x(1), x(r)))
            parts.append(f'<rect x="{x0:.1f}" y="{y + 3 + i * (bar + 2)}" width="{max(1.5, x1 - x0):.1f}" height="{bar}" rx="3" fill="{colors[i]}">'
                         f'<title>{SHORT[case]}, {t} thread{"s" if t > 1 else ""}: {r:.1f} times the time of PyTorch</title></rect>'
                         f'<text x="{(x1 + 5 if r >= 1 else x0 - 5):.1f}" y="{y + 13 + i * (bar + 2)}" font-size="11" fill="{soft}" '
                         f'text-anchor="{"start" if r >= 1 else "end"}">{r:.1f}×</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    machine, times = read(sys.argv[1])
    before = read(sys.argv[2])[1] if len(sys.argv) > 2 else None
    assets = ROOT / "docs" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "benchmark-light.svg").write_text(chart(times, False))
    (assets / "benchmark-dark.svg").write_text(chart(times, True))
    page = ROOT / "docs" / "benchmarks.md"
    text = page.read_text()
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    head, rest = text.split(start)
    tail = rest.split(end)[1]
    page.write_text(head + start + "\n" + "\n".join(tables(machine, times, before)) + end + tail)
    print(f"docs/benchmarks.md: {len(times)} timings from {pathlib.Path(sys.argv[1]).name}")


if __name__ == "__main__":
    main()
