package minitorch.nn;

import minitorch.Tensor;

/**
 * x for a positive number, alpha * (e^x - 1) otherwise (PyTorch: {@code torch.nn.ELU}). A layer, so that it fits in
 * a {@link Sequential}.
 */
public class ELU extends Module {
    private final double alpha;

    public ELU() {
        this(1.0);
    }

    public ELU(double alpha) {
        this.alpha = alpha;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.elu(x, alpha);
    }
}
