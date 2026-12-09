package minitorch.nn;

import minitorch.Tensor;

/**
 * The loss for yes-or-no answers given as raw scores: a sigmoid and {@link BCELoss} in one, worked out so that
 * nothing overflows (PyTorch: {@code torch.nn.BCEWithLogitsLoss}).
 */
public class BCEWithLogitsLoss {
    private final Tensor weight;
    private final Tensor posWeight;
    private final Reduction reduction;

    public BCEWithLogitsLoss() {
        this(null, Reduction.MEAN, null);
    }

    /**
     * {@code weight}: a weight for each number (broadcast), or null. {@code posWeight}: a weight for the items
     * whose target is 1, usually one number per class, or null.
     */
    public BCEWithLogitsLoss(Tensor weight, Reduction reduction, Tensor posWeight) {
        this.weight = weight;
        this.reduction = reduction;
        this.posWeight = posWeight;
    }

    public Tensor forward(Tensor input, Tensor target) {
        return Functional.binaryCrossEntropyWithLogits(input, target, weight, posWeight, reduction);
    }
}
