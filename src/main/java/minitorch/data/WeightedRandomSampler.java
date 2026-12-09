package minitorch.data;

import minitorch.Generator;

/**
 * Picks examples at random, each as likely as its weight is big (PyTorch:
 * {@code torch.utils.data.WeightedRandomSampler}); used to show rare classes more often. The weights need not add up
 * to 1. Without replacement no example comes twice in one pass.
 */
public class WeightedRandomSampler implements Sampler {
    private final double[] weights;
    private final int numSamples;
    private final boolean replacement;
    private final Generator generator;

    /** With replacement, from the global generator. */
    public WeightedRandomSampler(double[] weights, int numSamples) {
        this(weights, numSamples, true, null);
    }

    /** With {@code generator} null, the global generator. */
    public WeightedRandomSampler(double[] weights, int numSamples, boolean replacement, Generator generator) {
        if (numSamples <= 0) {
            throw new IllegalArgumentException("the number of samples must be above 0, got " + numSamples);
        }
        this.weights = weights.clone();
        this.numSamples = numSamples;
        this.replacement = replacement;
        this.generator = generator;
    }

    @Override
    public int[] indices() {
        return (generator != null ? generator : Generator.global()).multinomial(weights, numSamples, replacement);
    }

    @Override
    public int size() {
        return numSamples;
    }
}
