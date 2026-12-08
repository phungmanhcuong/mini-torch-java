"""Writes data/digits.csv: the 1,797 handwritten digits that ship with scikit-learn, one image per line.
   python3 tools/make_digits.py            (needs scikit-learn; the file is in the repo)

   A line is the digit (0 to 9), then the 64 pixels of the 8 x 8 image, row after row, each from 0 (white) to 16 (black).
   Source: E. Alpaydin, C. Kaynak, "Optical Recognition of Handwritten Digits", UCI Machine Learning Repository, 1998
   (the test part, as packaged by scikit-learn), licensed CC BY 4.0."""
import pathlib
import numpy as np
from sklearn.datasets import load_digits

digits = load_digits()
# A fixed random order, so that "the first 1,437 lines train, the last 360 test" is a fair split: in scikit-learn's own
# order the last images come from other writers than the first.
order = np.random.RandomState(0).permutation(len(digits.target))
lines = [",".join([str(int(digits.target[i]))] + [str(int(pixel)) for pixel in digits.data[i]]) for i in order]
out = pathlib.Path(__file__).resolve().parent.parent / "data" / "digits.csv"
out.write_text("\n".join(lines) + "\n")
print(f"data/digits.csv: {len(lines)} images, {out.stat().st_size:,} bytes")
