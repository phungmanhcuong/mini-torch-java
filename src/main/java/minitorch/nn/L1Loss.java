package minitorch.nn;

import minitorch.Tensor;

/** The absolute differences between two tensors: their mean, their sum or all of them (PyTorch: {@code torch.nn.L1Loss}). */
public class L1Loss {
    private final Reduction reduction;

    /** The mean: PyTorch's defaults. */
    public L1Loss() {
        this(Reduction.MEAN);
    }

    public L1Loss(Reduction reduction) {
        this.reduction = reduction;
    }

    public Tensor forward(Tensor input, Tensor target) {
        return Functional.l1Loss(input, target, reduction);
    }
}
