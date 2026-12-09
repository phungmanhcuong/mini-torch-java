package minitorch.nn;

import minitorch.Tensor;

/** Squared for small differences (below beta), absolute for big ones (PyTorch: {@code torch.nn.SmoothL1Loss}). */
public class SmoothL1Loss {
    private final Reduction reduction;
    private final double beta;

    /** The mean, beta = 1.0: PyTorch's defaults. */
    public SmoothL1Loss() {
        this(Reduction.MEAN, 1.0);
    }

    public SmoothL1Loss(Reduction reduction, double beta) {
        this.reduction = reduction;
        this.beta = beta;
    }

    public Tensor forward(Tensor input, Tensor target) {
        return Functional.smoothL1Loss(input, target, beta, reduction);
    }
}
