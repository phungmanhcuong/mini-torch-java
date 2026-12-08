"""Reads a weight file that the Java digits example saved, in real PyTorch, and tests the model with it.
   ./run.sh Digits target/digits.safetensors && python3 tools/check_java_weights.py target/digits.safetensors
   Prints how many of the 360 test images PyTorch reads right with Java's weights: the number Java printed."""
import sys
import torch
from safetensors.torch import load_file
import digits_torch as D

state = load_file(sys.argv[1])
state["bn1.num_batches_tracked"] = state["bn1.num_batches_tracked"].long()  # Java writes every number as a 32-bit float
model = D.Net()
model.load_state_dict(state)
images, labels = D.load()
right, total = D.accuracy(model, images[D.TRAIN:], labels[D.TRAIN:])
print(f"PyTorch, with the weights from {sys.argv[1]}: test {right} of {total} right ({100 * right / total:.1f}%)")
