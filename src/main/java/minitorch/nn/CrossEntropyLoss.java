package minitorch.nn;

import minitorch.Tensor;

/**
 * The loss for "pick one class out of several": the mean, over the rows, of minus the logarithm of the probability
 * the model gave to the right class (PyTorch: {@code torch.nn.CrossEntropyLoss}). It takes raw scores, not
 * probabilities: the softmax is part of it. A row whose target is {@code ignoreIndex} (-100 by default) is left out.
 * The long constructor has PyTorch's other options: a weight per class, the reduction, and label smoothing.
 */
public class CrossEntropyLoss {
    private final Tensor weight;
    private final int ignoreIndex;
    private final Reduction reduction;
    private final double labelSmoothing;

    public CrossEntropyLoss() {
        this(-100);
    }

    public CrossEntropyLoss(int ignoreIndex) {
        this(null, ignoreIndex, Reduction.MEAN, 0.0);
    }

    /** {@code weight}: one number per class, or null. {@code labelSmoothing}: 0 (none) to 1. */
    public CrossEntropyLoss(Tensor weight, int ignoreIndex, Reduction reduction, double labelSmoothing) {
        this.weight = weight;
        this.ignoreIndex = ignoreIndex;
        this.reduction = reduction;
        this.labelSmoothing = labelSmoothing;
    }

    /** Scores of shape (rows, classes) or (rows, classes, d1, ...) and the right class of each place. */
    public Tensor forward(Tensor scores, int[] targets) {
        return Functional.crossEntropy(scores, targets, weight, ignoreIndex, reduction, labelSmoothing);
    }

    /** Scores and, for each place, a probability for every class: two tensors of one shape. */
    public Tensor forward(Tensor scores, Tensor probabilities) {
        return Functional.crossEntropy(scores, probabilities, weight, reduction, labelSmoothing);
    }
}
