package minitorch.nn;

import minitorch.Tensor;

/**
 * The loss for log-probabilities and one right class per row: minus the log-probability of the right class
 * (PyTorch: {@code torch.nn.NLLLoss}). {@link CrossEntropyLoss} is this after a logSoftmax.
 */
public class NLLLoss {
    private final Tensor weight;
    private final int ignoreIndex;
    private final Reduction reduction;

    /** No class weights, the target -100 is left out, the mean: PyTorch's defaults. */
    public NLLLoss() {
        this(null, -100, Reduction.MEAN);
    }

    /** {@code weight}: one number per class, or null. */
    public NLLLoss(Tensor weight, int ignoreIndex, Reduction reduction) {
        this.weight = weight;
        this.ignoreIndex = ignoreIndex;
        this.reduction = reduction;
    }

    /** Log-probabilities of shape (rows, classes) or (rows, classes, d1, ...) and the right class of each place. */
    public Tensor forward(Tensor logProbabilities, int[] targets) {
        return Functional.nllLoss(logProbabilities, targets, weight, ignoreIndex, reduction);
    }
}
