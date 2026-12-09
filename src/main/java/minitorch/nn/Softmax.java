package minitorch.nn;

import minitorch.Tensor;

/**
 * Along one axis: every number becomes its share of the total after e^x, so the numbers are positive and add up
 * to 1 (PyTorch: {@code torch.nn.Softmax(dim)}). A layer, so that it fits in a {@link Sequential}.
 */
public class Softmax extends Module {
    private final int dim;

    public Softmax(int dim) {
        this.dim = dim;
    }

    @Override
    public Tensor forward(Tensor x) {
        return x.softmax(dim);
    }
}
