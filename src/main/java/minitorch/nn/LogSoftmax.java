package minitorch.nn;

import minitorch.Tensor;

/**
 * The logarithm of {@link Softmax}, worked out directly so that tiny shares are not lost
 * (PyTorch: {@code torch.nn.LogSoftmax(dim)}). A layer, so that it fits in a {@link Sequential}.
 */
public class LogSoftmax extends Module {
    private final int dim;

    public LogSoftmax(int dim) {
        this.dim = dim;
    }

    @Override
    public Tensor forward(Tensor x) {
        return x.logSoftmax(dim);
    }
}
