# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-08

A real language model runs on the library, the speed is measured against PyTorch, and the documents are split into
guides.

### Added
- Example 4, [SmolLM2-135M](docs/smollm2.md): the model built from the library's own operations. It gives the same
  scores and writes the same tokens as small-llm-json-cpu's engine and as PyTorch; `SmolLmCheck` compares the three.
- `Tensor.silu()`, `SiLU`, `RMSNorm`, `Functional.layerNorm` and `Functional.rmsNorm`.
- Weight files with 16-bit numbers (`F16` and `BF16`) are read.
- A [benchmark](docs/benchmarks.md) against PyTorch and against the engine this library started from
  (`benchmarks/run.sh`), with the results of an 8-core ARM server.
- Guides in `docs/`, `CONTRIBUTING.md`, `SECURITY.md`, `NOTICE`, and a check of the documents in CI
  (`tools/check_docs.py`).

### Changed
- Softmax, log-softmax, cross-entropy, LayerNorm and RMSNorm work one row at a time on all cores. The benchmark
  page shows the times before and after.
- The expected values in `expected/` are recorded with PyTorch 2.15.0 on Linux (they were recorded with 2.10.0 on
  macOS). The tests pass against both sets.

## [0.1.0] - 2026-12-08

The first version: tensors with gradients and about 35 operations; `Module` and the layers `Linear`, `Embedding`,
`LayerNorm`, `Dropout`, `Conv2d`, `MaxPool2d`, `BatchNorm2d`, `Sequential`; cross-entropy and MSE losses; `SGD`,
`Adam`, `AdamW`, `StepLR`, gradient clipping; `TensorDataset` and `DataLoader`; safetensors weight files; three
examples. Every result is checked against values recorded from PyTorch. Eight review rounds went into it: wrong
results on plain inputs first, then edge cases (one number as a tensor, NaN and infinite gradients, empty shapes,
wrong weight files).
