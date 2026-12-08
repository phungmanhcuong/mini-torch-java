package minitorch.data;

import minitorch.Tensor;

/**
 * A list of examples (PyTorch: {@code torch.utils.data.Dataset}). An example is a few tensors that belong together,
 * usually two: the input and the right answer.
 */
public interface Dataset {
    /** How many examples (PyTorch: {@code len(dataset)}). */
    int size();

    /** Example number {@code index} (PyTorch: {@code dataset[index]}). */
    Tensor[] get(int index);
}
