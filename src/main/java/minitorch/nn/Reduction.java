package minitorch.nn;

/**
 * What a loss does with its per-item values (PyTorch: the {@code reduction} argument): keep them all, take their
 * mean, or add them up. {@code BATCH_MEAN} is the sum divided by the number of rows, which only
 * {@link Functional#klDiv} knows (PyTorch: "batchmean").
 */
public enum Reduction {
    NONE, MEAN, SUM, BATCH_MEAN
}
