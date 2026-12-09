package minitorch.nn;

import minitorch.Tensor;

/**
 * log(1 + e^(beta * x)) / beta: a smooth relu (PyTorch: {@code torch.nn.Softplus}). A layer, so that it fits in a
 * {@link Sequential}.
 */
public class Softplus extends Module {
    private final double beta;
    private final double threshold;

    /** beta = 1 and threshold = 20, as in PyTorch. */
    public Softplus() {
        this(1.0, 20.0);
    }

    public Softplus(double beta, double threshold) {
        this.beta = beta;
        this.threshold = threshold;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.softplus(x, beta, threshold);
    }
}
