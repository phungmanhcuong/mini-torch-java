# A real language model: SmolLM2

[`SmolLm.java`](../src/main/java/minitorch/examples/SmolLm.java) builds SmolLM2-135M, a small Llama-style language
model with 135 million weights in 30 layers, out of this library's ordinary operations. It loads the weight files
that Hugging Face ships (16-bit numbers) and the ones that
[small-llm-json-cpu](https://github.com/phungmanhcuong/small-llm-json-cpu) saves after fine-tuning (32-bit numbers),
gives the same scores as other programs do, writes the same text, and can be trained further.

It is here as a proof and as a lesson: nothing in the model is special. Attention is three matrix products and a
softmax; the positions are a multiplication by constants.

## The model in five steps

| Step | In the code | From the library |
|---|---|---|
| Each token number becomes a row of 576 numbers | `Body.embedding` | `Embedding` |
| Positions: pairs of numbers are turned by an angle that grows along the text | `Positions.rotate` | `slice`, `neg`, `cat`, `mul`, `add` |
| Attention: each token mixes in the values of the tokens before it | `Attention.forward` | `Linear`, `matmul`, `softmax`, `indexSelect` (3 key/value heads serve 9 query heads) |
| The feed-forward part, each token alone | `FeedForward.forward` | `Linear`, `silu`, `mul` |
| Norms, and the output layer that reuses the embedding table | `Block`, `Net.scores` | `RMSNorm`, `Functional.linear` |

## Checked against two other programs

The same weights, prompts and training batches go through three programs: this library, small-llm-json-cpu's own
engine (NumPy), and PyTorch (the model written out in [`tools/smollm_torch.py`](../tools/smollm_torch.py)). Run on
an 8-core ARM server:

| Check | Result |
|---|---|
| 6 test messages, trained model: the 8 highest scores for the next token | within 1.4 parts in 1,000,000 of the biggest score, against both other programs |
| The same 6 messages: the first 12 tokens the model writes | the same tokens in all three (the start of the JSON answer) |
| 6 training steps from the pretrained weights, loss of step 1 | 1.869309 here, 1.869309 in small-llm-json-cpu, 1.869285 in PyTorch |
| Loss of step 6 | 0.125832 here, 0.125867 in small-llm-json-cpu, 0.125928 in PyTorch |
| Biggest gap over the 6 steps | 2.8 parts in 10,000 from small-llm-json-cpu, 7.6 from PyTorch; those two are 4.8 apart from each other |
| Seconds per training step (4 examples, 8 threads) | 5.1 here, 2.1 in small-llm-json-cpu (NumPy), 2.3 in PyTorch |

The first training step is the clean comparison: all three start from the same weights. After that each program's
rounding feeds its next step, so correct programs drift apart slowly. The check therefore asks for 1 part in
10,000 on step 1 and 1 part in 1,000 after it, and prints how far the two other programs are from each other.

A tiny version of the model (2 layers, random weights) is part of the normal tests, against values recorded from
PyTorch: its scores, every gradient, 4 training steps and the tokens it writes
([`SmolLmTest`](../src/test/java/minitorch/examples/SmolLmTest.java)).

## Run it yourself

You need the two model folders (each with `config.json` and `model.safetensors`) and a checkout of
small-llm-json-cpu with its data made (`python make_data.py`).

```sh
# 1. what small-llm-json-cpu's engine gives (needs numpy)
python tools/smollm_reference.py ../small-llm-json-cpu TRAINED_DIR PRETRAINED_DIR reference.json
# 2. add what PyTorch gives (needs torch and safetensors)
python tools/smollm_torch.py full TRAINED_DIR PRETRAINED_DIR reference.json
# 3. the check
mvn -q -DskipTests compile
java -Xmx20g --add-modules jdk.incubator.vector -cp target/classes \
     minitorch.examples.SmolLmCheck TRAINED_DIR PRETRAINED_DIR reference.json 8
```

`PRETRAINED_DIR` is `HuggingFaceTB/SmolLM2-135M-Instruct` from Hugging Face; `TRAINED_DIR` is a dense model
fine-tuned by small-llm-json-cpu's `train.py`. The check ends with `SMOLLM CHECK PASSED`.

## What it costs

One training step needs about 20 GB of memory here: every operation keeps its result until `backward()` has run,
and the plain operations make more results than a hand-fused attention does. Speed is in
[benchmarks](benchmarks.md). small-llm-json-cpu, which has attention and the norms fused by hand, is the better
tool for actually fine-tuning this model on a CPU.

---
[README](../README.md) · [Getting started](getting-started.md) · [PyTorch to Java](pytorch-to-java.md) · [How it works](how-it-works.md) · [Accuracy](accuracy.md) · [Benchmarks](benchmarks.md) · [SmolLM2](smollm2.md) · [Differences](differences.md)
