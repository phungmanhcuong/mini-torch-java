package minitorch.nn;

import minitorch.Tensor;

/**
 * The loss for yes-or-no answers given as probabilities (PyTorch: {@code torch.nn.BCELoss}). For raw scores use
 * {@link BCEWithLogitsLoss}, which is steadier.
 */
public class BCELoss {
    private final Tensor weight;
    private final Reduction reduction;

    public BCELoss() {
        this(null, Reduction.MEAN);
    }

    /** {@code weight}: a weight for each number (broadcast), or null. */
    public BCELoss(Tensor weight, Reduction reduction) {
        this.weight = weight;
        this.reduction = reduction;
    }

    public Tensor forward(Tensor input, Tensor target) {
        return Functional.binaryCrossEntropy(input, target, weight, reduction);
    }
}
