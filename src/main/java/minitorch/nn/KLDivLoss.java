package minitorch.nn;

import minitorch.Tensor;

/**
 * How far a spread of probabilities is from a target spread (PyTorch: {@code torch.nn.KLDivLoss}). The input holds
 * log-probabilities. Use {@code Reduction.BATCH_MEAN} for the value the math books give; the default, the mean over
 * every number, is PyTorch's default and is smaller by the number of classes.
 */
public class KLDivLoss {
    private final Reduction reduction;
    private final boolean logTarget;

    public KLDivLoss() {
        this(Reduction.MEAN, false);
    }

    /** {@code logTarget}: whether the target holds logarithms of probabilities, not probabilities. */
    public KLDivLoss(Reduction reduction, boolean logTarget) {
        this.reduction = reduction;
        this.logTarget = logTarget;
    }

    public Tensor forward(Tensor input, Tensor target) {
        return Functional.klDiv(input, target, reduction, logTarget);
    }
}
