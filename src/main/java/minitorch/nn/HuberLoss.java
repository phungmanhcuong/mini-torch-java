package minitorch.nn;

import minitorch.Tensor;

/** Squared for differences up to delta, a straight line beyond (PyTorch: {@code torch.nn.HuberLoss}). */
public class HuberLoss {
    private final Reduction reduction;
    private final double delta;

    /** The mean, delta = 1.0: PyTorch's defaults. */
    public HuberLoss() {
        this(Reduction.MEAN, 1.0);
    }

    public HuberLoss(Reduction reduction, double delta) {
        this.reduction = reduction;
        this.delta = delta;
    }

    public Tensor forward(Tensor input, Tensor target) {
        return Functional.huberLoss(input, target, delta, reduction);
    }
}
