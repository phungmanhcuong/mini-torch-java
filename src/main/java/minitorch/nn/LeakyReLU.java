package minitorch.nn;

import minitorch.Tensor;

/**
 * x for a positive number, a small share of x otherwise (PyTorch: {@code torch.nn.LeakyReLU}). A layer, so that it
 * fits in a {@link Sequential}.
 */
public class LeakyReLU extends Module {
    private final double negativeSlope;

    /** The share for negative numbers is 0.01, as in PyTorch. */
    public LeakyReLU() {
        this(0.01);
    }

    public LeakyReLU(double negativeSlope) {
        this.negativeSlope = negativeSlope;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.leakyRelu(x, negativeSlope);
    }
}
