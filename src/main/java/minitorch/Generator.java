package minitorch;

import java.util.Random;

/**
 * A source of random numbers of one's own, apart from the shared one that {@link Torch#manualSeed} restarts
 * (PyTorch: {@code torch.Generator().manual_seed(42)}). Give it to {@code Torch.rand}, {@code randn},
 * {@code randint}, {@code randperm}, {@code normal}, {@code bernoulli} or {@code multinomial}.
 *
 * <p>What differs from PyTorch: the numbers come from Java's generator, so a seed gives the same numbers on every
 * run, but not PyTorch's numbers.
 */
public final class Generator {
    /** PyTorch's seed of a new generator: {@code torch.Generator().initial_seed()}. */
    public static final long DEFAULT_SEED = 67280421310721L;

    private Random random;
    private long seed;

    /** A generator started from {@link #DEFAULT_SEED}, as PyTorch's {@code torch.Generator()}. */
    public Generator() {
        this(DEFAULT_SEED);
    }

    public Generator(long seed) {
        manualSeed(seed);
    }

    /** Restarts the numbers from this seed; returns this generator (PyTorch: {@code g.manual_seed(seed)}). */
    public synchronized Generator manualSeed(long seed) {
        this.seed = seed;
        this.random = new Random(seed);
        return this;
    }

    /** The seed it was last started from (PyTorch: {@code g.initial_seed()}). */
    public synchronized long initialSeed() {
        return seed;
    }

    synchronized Random random() {
        return random;
    }
}
