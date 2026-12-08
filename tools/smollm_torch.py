"""The SmolLM2 model in real PyTorch, written out plainly (no transformers library), as the judge for
minitorch.examples.SmolLm.
   python tools/smollm_torch.py tiny
       a tiny model with random weights: writes expected/smollm_tiny.json, which the Java tests read
   python tools/smollm_torch.py full TRAINED_MODEL_DIR PRETRAINED_MODEL_DIR REFERENCE.json [THREADS]
       the real model: adds PyTorch's scores, written tokens, losses and seconds per step to the reference file
       that tools/smollm_reference.py made"""
import json
import math
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
F = torch.nn.functional


class Attention(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q_proj = torch.nn.Linear(c["hidden_size"], c["heads"] * c["head_dim"], bias=False)
        self.k_proj = torch.nn.Linear(c["hidden_size"], c["kv_heads"] * c["head_dim"], bias=False)
        self.v_proj = torch.nn.Linear(c["hidden_size"], c["kv_heads"] * c["head_dim"], bias=False)
        self.o_proj = torch.nn.Linear(c["heads"] * c["head_dim"], c["hidden_size"], bias=False)

    def forward(self, x, cos, sin, mask):
        c, (rows, length, _) = self.c, x.shape
        d, group = c["head_dim"], c["heads"] // c["kv_heads"]

        def rotate(t):  # pairs (i, i + half) turned by their angle
            swapped = torch.cat((-t[..., d // 2:], t[..., :d // 2]), -1)
            return t * cos + swapped * sin

        q = rotate(self.q_proj(x).reshape(rows, length, c["heads"], d).transpose(1, 2))
        k = rotate(self.k_proj(x).reshape(rows, length, c["kv_heads"], d).transpose(1, 2)).repeat_interleave(group, 1)
        v = self.v_proj(x).reshape(rows, length, c["kv_heads"], d).transpose(1, 2).repeat_interleave(group, 1)
        scores = q @ k.transpose(2, 3) * (1.0 / math.sqrt(d)) + mask
        return self.o_proj((scores.softmax(-1) @ v).transpose(1, 2).reshape(rows, length, c["heads"] * d))


class FeedForward(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = torch.nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.up_proj = torch.nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.down_proj = torch.nn.Linear(c["intermediate_size"], c["hidden_size"], bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = torch.nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.self_attn = Attention(c)
        self.post_attention_layernorm = torch.nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])
        self.mlp = FeedForward(c)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Body(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = torch.nn.ModuleList(Block(c) for _ in range(c["layers"]))
        self.norm = torch.nn.RMSNorm(c["hidden_size"], eps=c["rms_norm_eps"])


class Net(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.model = Body(c)

    def hidden(self, ids):  # (rows, length) -> (rows, length, hidden)
        c, length = self.c, ids.shape[1]
        d = c["head_dim"]
        speeds = 1.0 / (torch.tensor(float(c["rope_theta"])) ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        angles = torch.arange(length, dtype=torch.float32)[:, None] * speeds
        angles = torch.cat((angles, angles), -1)
        cos, sin = angles.cos()[None, None], angles.sin()[None, None]
        mask = torch.full((length, length), float("-inf")).triu(1)
        x = self.model.embed_tokens(ids)
        for layer in self.model.layers:
            x = layer(x, cos, sin, mask)
        return self.model.norm(x)

    def scores(self, hidden):
        return F.linear(hidden, self.model.embed_tokens.weight)

    def loss(self, ids, labels):
        hidden, labels = self.hidden(ids)[:, :-1], labels[:, 1:]
        scored = labels != -100
        return F.cross_entropy(self.scores(hidden[scored]), labels[scored])


def box(t):
    t = t.detach().to(torch.float32)
    return {"shape": list(t.shape), "data": [float(x) for x in t.reshape(-1)]}


def tiny():
    """A model small enough for a test file: 2 layers, 4 heads sharing 2 key/value heads, 37 tokens."""
    torch.manual_seed(0)
    c = {"vocab_size": 37, "hidden_size": 16, "intermediate_size": 24, "layers": 2, "heads": 4, "kv_heads": 2,
         "head_dim": 4, "rms_norm_eps": 1e-5, "rope_theta": 100000.0}
    net = Net(c)
    with torch.no_grad():
        for name, weight in net.named_parameters():  # norm weights away from 1, so that a missing norm shows
            if "norm" in name:
                weight.copy_(torch.rand(weight.shape) + 0.5)
    ids = torch.randint(0, c["vocab_size"], (2, 7))
    labels = ids.clone()
    labels[:, :3] = -100
    labels[1, 6] = -100
    out = {"torch": torch.__version__, "config": c, "state": {k: box(v) for k, v in net.state_dict().items()},
           "ids": ids.reshape(-1).tolist(), "labels": labels.reshape(-1).tolist(), "rows": 2, "length": 7}
    out["scores"] = box(net.scores(net.hidden(ids)))
    prompt = ids[0, :4]
    text = prompt.clone()
    with torch.no_grad():
        for _ in range(5):
            text = torch.cat((text, net.scores(net.hidden(text[None])[:, -1]).argmax(-1)))
    out["prompt"], out["written"] = prompt.tolist(), text[4:].tolist()
    loss = net.loss(ids, labels)
    loss.backward()
    out["loss"] = float(loss.detach())
    out["grads"] = {k: box(v.grad) for k, v in net.named_parameters()}
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
    out["losses"] = []
    for _ in range(4):
        loss = net.loss(ids, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        out["losses"].append(float(loss))
    (ROOT / "expected" / "smollm_tiny.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"expected/smollm_tiny.json: loss {out['loss']:.6f}, steps {[round(x, 4) for x in out['losses']]}, wrote {out['written']}")


def load(folder):
    from safetensors.torch import load_file
    raw = json.loads((pathlib.Path(folder) / "config.json").read_text())
    c = {"vocab_size": raw["vocab_size"], "hidden_size": raw["hidden_size"], "intermediate_size": raw["intermediate_size"],
         "layers": raw["num_hidden_layers"], "heads": raw["num_attention_heads"], "kv_heads": raw["num_key_value_heads"],
         "head_dim": raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"],
         "rms_norm_eps": raw["rms_norm_eps"], "rope_theta": raw["rope_theta"]}
    net = Net(c)
    state = {k: v.to(torch.float32) for k, v in load_file(str(pathlib.Path(folder) / "model.safetensors")).items()}
    net.load_state_dict(state)
    return net.eval()  # test mode until training starts; this model has no layer that differs, but say it anyway


def full(trained, pretrained, reference, threads):
    torch.set_num_threads(threads)
    path = pathlib.Path(reference)
    ref = json.loads(path.read_text())
    net = load(trained)
    ref["torch_written"] = []
    with torch.no_grad():
        for prompt, top in zip(ref["prompts"], ref["top"]):
            last = net.scores(net.hidden(torch.tensor([prompt]))[:, -1])[0]
            top["torch"] = [float(last[i]) for i in top["ids"]]
            text = torch.tensor(prompt)
            for _ in range(ref["new_tokens"]):
                nxt = net.scores(net.hidden(text[None])[:, -1]).argmax(-1)
                text = torch.cat((text, nxt))
                if int(nxt) == ref["end_id"]:
                    break
            ref["torch_written"].append(text[len(prompt):].tolist())
    net = load(pretrained).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=ref["lr"], betas=(0.9, 0.95), weight_decay=0.0)
    ref["torch_losses"], seconds = [], []
    for batch in ref["batches"]:
        ids = torch.tensor(batch["ids"]).reshape(batch["rows"], batch["length"])
        labels = torch.tensor(batch["labels"]).reshape(batch["rows"], batch["length"])
        start = time.perf_counter()
        loss = net.loss(ids, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        seconds.append(time.perf_counter() - start)
        ref["torch_losses"].append(float(loss.detach()))
    ref.setdefault("seconds", {})[f"PyTorch, {threads} threads"] = seconds
    ref["torch"] = torch.__version__
    path.write_text(json.dumps(ref) + "\n")
    print("PyTorch losses:", [round(x, 6) for x in ref["torch_losses"]], "seconds per step:", [round(s, 2) for s in seconds])


if __name__ == "__main__":
    if sys.argv[1] == "tiny":
        tiny()
    else:
        full(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else torch.get_num_threads())
