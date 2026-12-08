package minitorch.nn;

import minitorch.Tensor;

/**
 * The loss for "pick one class out of several": the mean, over the rows, of minus the logarithm of the probability
 * the model gave to the right class (PyTorch: {@code torch.nn.CrossEntropyLoss}). It takes raw scores, not
 * probabilities: the softmax is part of it. A row whose target is {@code ignoreIndex} (-100 by default) is left out.
 */
public class CrossEntropyLoss {
    private final int ignoreIndex;

    public CrossEntropyLoss() {
        this(-100);
    }

    public CrossEntropyLoss(int ignoreIndex) {
        this.ignoreIndex = ignoreIndex;
    }

    /** Scores of shape (rows, classes) and the right class of each row. */
    public Tensor forward(Tensor scores, int[] targets) {
        return Functional.crossEntropy(scores, targets, ignoreIndex);
    }
}
