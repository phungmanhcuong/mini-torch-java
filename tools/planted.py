"""Proves that the tests can fail: plants one mistake at a time in the Java code, runs the tests from a clean build,
   and checks that they fail. Each file is put back afterwards.
   python3 tools/planted.py            (takes about a minute; needs a clean git state for the files it touches)"""
import pathlib, re, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src/main/java/minitorch"
PLANTS = [  # (what, file, the right code, the wrong code)
    ("a wrong sign in the gradient of a - b", "Tensor.java",
     "        }, AS_IT_IS, (g, a, b, back, start, end) -> {\n            for (int i = start; i < end; i++) {\n"
     "                back[i] = -g[i];",
     "        }, AS_IT_IS, (g, a, b, back, start, end) -> {\n            for (int i = start; i < end; i++) {\n"
     "                back[i] = g[i];"),
    ("Adam without its start-at-0 correction", "optim/Adam.java",
     "double stepSize = rate / (1.0 - Math.pow(b1, step));", "double stepSize = rate;"),
    ("max pooling that looks one row too low", "nn/Functional.java",
     "int y = oy * stride - padding + i;", "int y = oy * stride - padding + i + 1;"),
    ("BatchNorm that ignores eval()", "nn/BatchNorm2d.java",
     "if (isTraining()) {", "if (isTraining() || !isTraining()) {"),
    ("a broadcast gradient that adds up the first copy only", "Broadcast.java",
     "                    sums[i] += grad[at + i];", "                    sums[i] += grad[i];"),
    ("a vector silu gradient without the x * s * (1 - s) part", "VectorRows.java",
     "        return x.mul(s).mul(rest).add(s);", "        return s;"),
    ("SmolLM2's one-pass gate that passes x, not silu(x), back to up", "examples/VectorSwiGlu.java",
     "        FloatVector upGrad = gs.mul(silu);", "        FloatVector upGrad = gs.mul(xs);"),
]

missed = 0
for what, name, right, wrong in PLANTS:
    path = SRC / name
    original = path.read_text()
    assert original.count(right) == 1, f"{name}: the code to change was not found exactly once"
    path.write_text(original.replace(right, wrong))
    try:
        run = subprocess.run(["mvn", "-q", "-o", "clean", "test"], cwd=ROOT, capture_output=True, text=True)
    finally:
        path.write_text(original)
    lines = [line for line in run.stdout.splitlines() if re.search(r"ERROR\].*(PyTorch gives|expected|Exception|a nudge says)", line)]
    first = re.sub(r"^\[ERROR\]\s*", "", lines[0])[:150] if lines else "(no test line found)"
    if run.returncode == 0:
        missed += 1
        print(f"MISSED   {what}: the tests still pass")
    else:
        print(f"caught   {what}\n         first failure: {first}")
print(f"{len(PLANTS) - missed} of {len(PLANTS)} planted mistakes caught")
sys.exit(1 if missed else 0)
