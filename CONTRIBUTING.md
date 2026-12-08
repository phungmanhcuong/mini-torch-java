# Contributing

Thanks for helping. A bug report with the smallest PyTorch program that gives another result is the most useful
thing you can send.

## Set up

You need JDK 17 or newer and Maven. Nothing else: the library has no dependencies, and the values that PyTorch
gave for every test case are files in `expected/`.

```bash
git clone https://github.com/phungmanhcuong/mini-torch-java && cd mini-torch-java
mvn test          # every test, twice: with Java's vector module and with plain loops
```

CI runs the same on Java 17 and 21, checks the documents, and scans the code with SonarQube. A pull request merges
when the check `sonar / sonar` passes: no new issue, and at least 80% of the changed lines run in a test.

## Rules for changes

- **PyTorch is the judge.** A new operation or layer comes with cases in `tools/record_expected.py`. Run it (it needs
  Python with `torch`) and commit the changed files in `expected/`; the Java tests then compare result and
  gradients with what PyTorch gave.
- **Run a claim before you trust it.** "PyTorch does X here" is checked by running PyTorch, and the test says what
  it printed.
- **Keep it readable.** This library is for learning: one idea per class, comments in plain words, no clever
  tricks without a sentence that says why.
- **Say what is left out.** If a PyTorch option is not supported, refuse it with a clear message and add a line to
  [docs/differences.md](docs/differences.md).

## Checks worth running by hand

```bash
python tools/planted.py                      # plants 5 mistakes, one at a time; the tests must catch each
python tools/check_docs.py                   # every link and every class named in the documents exists
./run.sh Digits target/digits.safetensors && (cd tools && python check_java_weights.py ../target/digits.safetensors)
benchmarks/run.sh my-machine                 # the benchmark; see docs/benchmarks.md
```

## Docs

The tables and the chart in `docs/benchmarks.md` are written by `benchmarks/report.py` from a results file; do not
edit that part by hand.
