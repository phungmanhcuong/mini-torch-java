"""What small-llm-json-cpu's own engine (NumPy) gives for the SmolLM2 checks: written to a JSON file that the Java
check (minitorch.examples.SmolLmCheck) and tools/smollm_torch.py read.
   python tools/smollm_reference.py OLD_REPO TRAINED_MODEL_DIR PRETRAINED_MODEL_DIR OUT.json [DATA_DIR]
Needs numpy and a checkout of small-llm-json-cpu (OLD_REPO); it does not need torch. DATA_DIR holds that project's
train.jsonl and test_new.jsonl (made by its make_data.py); by default OLD_REPO/data.

 - With the trained model: for 6 test messages, the 8 highest scores for the next token, and the first 12 tokens
   the model writes.
 - With the pretrained model: the loss of each of 6 training steps (4 examples each, AdamW as that project uses it:
   lr 0.0002, betas 0.9 and 0.95, no weight decay, gradients clipped to length 1)."""
import json
import pathlib
import sys
import time

OLD, TRAINED, PRETRAINED, OUT = sys.argv[1:5]
sys.path.insert(0, OLD)
import numpy as np  # noqa: E402
from smalljson.core.model import hidden_states, scores, write  # noqa: E402
from smalljson.core.training import FORMAT, encode, optimizer, step  # noqa: E402
from smalljson.math import no_grad  # noqa: E402
from smalljson.support.checkpoint import Checkpoint  # noqa: E402
from smalljson.support.data import JsonlFile  # noqa: E402

STEPS, ROWS, LR, TOP, NEW_TOKENS = 6, 4, 2e-4, 8, 12
data = pathlib.Path(sys.argv[5]) if len(sys.argv) > 5 else pathlib.Path(OLD) / "data"
out = {"lr": LR, "new_tokens": NEW_TOKENS}

checkpoint = Checkpoint(TRAINED)
model, kind = checkpoint.load()
tokenizer = checkpoint.tokenizer()
end_id = tokenizer.token_id(FORMAT.END)
prompts = [tokenizer.encode(FORMAT.prompt(example.message)) for example in JsonlFile(data / "test_new.jsonl").examples()[:6]]
out["end_id"], out["prompts"], out["top"], out["written"] = end_id, prompts, [], []
for prompt in prompts:
    with no_grad():
        last = scores(model, hidden_states(model, np.array([prompt]))[:, -1]).data[0]
    best = np.argsort(-last)[:TOP]
    out["top"].append({"ids": [int(i) for i in best], "old": [float(last[i]) for i in best]})
    out["written"].append(write(model, [prompt], end_id=end_id, pad_id=end_id, max_new_tokens=NEW_TOKENS)[0])
out["written_text"] = [tokenizer.decode(ids) for ids in out["written"]] if hasattr(tokenizer, "decode") else []

model, kind = Checkpoint(PRETRAINED).load()
examples = JsonlFile(data / "train.jsonl").examples()[:STEPS * ROWS]
adamw = optimizer(model.weights_to_train(0), LR)
out["batches"], out["old_losses"], seconds = [], [], []
for number in range(STEPS):
    batch = encode(examples[number * ROWS:(number + 1) * ROWS], tokenizer)
    out["batches"].append({"rows": int(batch.ids.shape[0]), "length": int(batch.ids.shape[1]),
                           "ids": [int(i) for i in batch.ids.reshape(-1)], "labels": [int(i) for i in batch.labels.reshape(-1)]})
    start = time.perf_counter()
    out["old_losses"].append(float(step(model, kind, adamw, batch, LR, 0.0)))
    seconds.append(time.perf_counter() - start)
    print(f"step {number + 1}: loss {out['old_losses'][-1]:.6f} ({seconds[-1]:.2f} s)", flush=True)
out["seconds"] = {"small-llm-json-cpu (NumPy)": seconds}
pathlib.Path(OUT).write_text(json.dumps(out) + "\n")
print("written:", out["written_text"][:2])
