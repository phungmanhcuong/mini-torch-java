package minitorch.data;

import minitorch.Generator;

/**
 * The examples in a random order (PyTorch: {@code torch.utils.data.RandomSampler}), with PyTorch's numbers for the
 * same seed. Without replacement, every example comes once per pass; asking for more samples than examples gives
 * whole random orders one after another, and the start of one more. With replacement, every sample is any example.
 *
 * <p>As in PyTorch, a pass without replacement draws one random order more than it uses when the number of samples
 * is a whole multiple of the number of examples, so a shared generator moves on as far as PyTorch's does.
 *
 * <p>Without a generator, every pass takes a seed from {@link Generator#global()} and starts a generator of its own
 * from it, as PyTorch does.
 */
public class RandomSampler implements Sampler {
    private final Dataset dataset;
    private final boolean replacement;
    private final int numSamples;
    private final Generator generator;

    /** Each example once per pass, in a new order each time, from the global generator. */
    public RandomSampler(Dataset dataset) {
        this(dataset, false, -1, null);
    }

    /**
     * Every setting, in PyTorch's order.
     *
     * @param numSamples how many samples one pass gives; -1 (PyTorch: None) for as many as there are examples
     * @param generator  where the random numbers come from; null for the global generator
     */
    public RandomSampler(Dataset dataset, boolean replacement, int numSamples, Generator generator) {
        int samples = numSamples == -1 ? dataset.size() : numSamples;
        if (samples <= 0) {
            throw new IllegalArgumentException("the number of samples must be above 0, got " + samples
                                               + " (PyTorch refuses it too)");
        }
        this.dataset = dataset;
        this.replacement = replacement;
        this.numSamples = samples;
        this.generator = generator;
    }

    @Override
    public int[] indices() {
        int n = dataset.size();
        Generator random = generator != null ? generator : new Generator(Generator.global().randomLong());
        if (replacement) {
            return random.randint(n, numSamples);
        }
        int[] all = new int[numSamples];
        for (int done = 0; done <= numSamples - n; done += n) {
            System.arraycopy(random.randperm(n), 0, all, done, n);
        }
        // as PyTorch: one more order for the samples left over, drawn even when none are left
        int left = numSamples % n;
        System.arraycopy(random.randperm(n), 0, all, numSamples - left, left);
        return all;
    }

    @Override
    public int size() {
        return numSamples;
    }
}
