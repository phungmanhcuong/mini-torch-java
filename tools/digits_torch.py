"""The digits example in real PyTorch, so that the Java version can be compared with it step by step.
   python3 tools/digits_torch.py           (needs torch and safetensors; what it writes is in the repo)

   Writes expected/digits_start.safetensors (the starting weights, which the Java test loads) and expected/digits.json
   (the loss of every step, and the accuracy after 5 passes over the training images).
   No shuffling: both versions see the same batches in the same order."""
import json, pathlib
import torch
from safetensors.torch import save_file

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRAIN, BATCH, EPOCHS, LR = 1437, 32, 5, 0.01


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # No bias here: BatchNorm takes the mean off again, so a bias before it changes nothing. Its true gradient is
        # 0, what arrives is rounding noise, and Adam turns even tiny noise into full-size steps.
        self.conv1 = torch.nn.Conv2d(1, 8, 3, padding=1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(8)
        self.pool = torch.nn.MaxPool2d(2)
        self.conv2 = torch.nn.Conv2d(8, 16, 3, padding=1)
        self.fc = torch.nn.Linear(16 * 2 * 2, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))   # (batch, 8, 4, 4)
        x = self.pool(torch.relu(self.conv2(x)))             # (batch, 16, 2, 2)
        return self.fc(x.flatten(1))


def load():
    rows = [[int(v) for v in line.split(",")] for line in (ROOT / "data" / "digits.csv").read_text().split()]
    labels = torch.tensor([row[0] for row in rows])
    images = torch.tensor([row[1:] for row in rows], dtype=torch.float32).reshape(-1, 1, 8, 8) / 16.0
    return images, labels


def accuracy(model, images, labels):
    model.eval()
    with torch.no_grad():
        right = (model(images).argmax(-1) == labels).sum().item()
    model.train()
    return right, len(labels)


if __name__ == "__main__":
    torch.manual_seed(0)
    images, labels = load()
    model = Net()
    save_file(model.state_dict(), str(ROOT / "expected" / "digits_start.safetensors"))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    losses = []
    for epoch in range(EPOCHS):
        for start in range(0, TRAIN, BATCH):
            x, y = images[start:min(TRAIN, start + BATCH)], labels[start:min(TRAIN, start + BATCH)]
            loss = torch.nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    right, total = accuracy(model, images[TRAIN:], labels[TRAIN:])
    out = {"torch": torch.__version__, "train": TRAIN, "batch": BATCH, "epochs": EPOCHS, "lr": LR,
           "losses": losses, "steps": len(losses),
           "test_right": right, "test_total": total}
    (ROOT / "expected" / "digits.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(losses)} steps; first loss {losses[0]:.4f}, last {losses[-1]:.4f}; test {right} of {total} ({100 * right / total:.1f}%)")
