package minitorch;

import java.util.Arrays;
import java.util.Random;

/**
 * A stream of random numbers of its own, started from a seed (PyTorch: {@code torch.Generator}). It is PyTorch's
 * generator, the Mersenne Twister "mt19937", and it draws permutations, whole numbers and weighted picks the way
 * PyTorch's CPU code does, so for the same seed these come out as in PyTorch:
 *
 * <pre>
 * Generator g = new Generator(42);            // torch.Generator().manual_seed(42)
 * int[] order = g.randperm(10);               // torch.randperm(10, generator=g)
 * </pre>
 *
 * The data loader, the samplers and {@code Datasets.randomSplit} take one, and so do {@code Torch.randint},
 * {@code randperm} and {@code multinomial}, which give PyTorch's numbers from it. Those without one use
 * {@link #global()}, the generator that {@link Torch#manualSeed} restarts.
 *
 * <p>What differs from PyTorch: {@code Torch.rand}, {@code randn}, {@code normal} and {@code bernoulli} with a
 * generator draw from a Java generator kept inside it and restarted by {@link #manualSeed}, so a seed gives the same
 * numbers on every run, but not PyTorch's numbers.
 */
public final class Generator {
    /** PyTorch's seed of a new generator: {@code torch.Generator().initial_seed()}. */
    public static final long DEFAULT_SEED = 67280421310721L;

    private static final int N = 624;
    private static final int M = 397;
    private static final Generator GLOBAL = new Generator(0);

    private final int[] state = new int[N];
    private int next;
    private long seed;
    private Random javaRandom;

    /** A generator started from {@link #DEFAULT_SEED}, as PyTorch's {@code torch.Generator()}. */
    public Generator() {
        this(DEFAULT_SEED);
    }

    public Generator(long seed) {
        manualSeed(seed);
    }

    /** The generator used where none is given (PyTorch: {@code torch.default_generator}). It starts at seed 0. */
    public static Generator global() {
        return GLOBAL;
    }

    /** Starts the stream again from this seed, and returns this generator (PyTorch: {@code manual_seed}). */
    public synchronized Generator manualSeed(long seed) {
        this.seed = seed;
        state[0] = (int) seed;  // as PyTorch: the lower 32 bits of the seed
        for (int i = 1; i < N; i++) {
            state[i] = 1812433253 * (state[i - 1] ^ (state[i - 1] >>> 30)) + i;
        }
        next = N;
        javaRandom = new Random(seed);
        return this;
    }

    /** The seed the stream was last started from (PyTorch: {@code initial_seed()}). */
    public synchronized long initialSeed() {
        return seed;
    }

    /** The Java generator for the random tensors PyTorch fills in other ways ({@code rand}, {@code randn}). */
    synchronized Random javaRandom() {
        return javaRandom;
    }

    /** The next 32 random bits. */
    public synchronized int random() {
        if (next >= N) {
            refill();
        }
        int y = state[next++];
        y ^= y >>> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        return y ^ (y >>> 18);
    }

    private void refill() {
        for (int k = 0; k < N; k++) {
            int y = (state[k] & 0x80000000) | (state[(k + 1) % N] & 0x7fffffff);
            state[k] = state[(k + M) % N] ^ (y >>> 1) ^ ((y & 1) != 0 ? 0x9908b0df : 0);
        }
        next = 0;
    }

    /** The next 64 random bits: two draws of 32, the first one on top. */
    public synchronized long random64() {
        long high = random();
        return (high << 32) | (random() & 0xFFFFFFFFL);
    }

    /** A whole number from 0 to 2^63 - 1 (PyTorch: {@code torch.empty((), dtype=torch.int64).random_()}). */
    public long randomLong() {
        return random64() & Long.MAX_VALUE;
    }

    /** A number spread evenly from 0 (included) to 1 (not included), with 53 random bits, as PyTorch's doubles. */
    public double nextDouble() {
        return (random64() & ((1L << 53) - 1)) * 0x1.0p-53;
    }

    /** 0, 1, ..., n - 1 in a random order (PyTorch: {@code torch.randperm(n, generator=g)}). */
    public synchronized int[] randperm(int n) {
        if (n < 0) {
            throw new IllegalArgumentException("randperm needs n of 0 or more; it is " + n);
        }
        int[] order = new int[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        for (int i = 0; i < n - 1; i++) {
            int z = (int) ((random() & 0xFFFFFFFFL) % (n - i));
            int kept = order[i];
            order[i] = order[z + i];
            order[z + i] = kept;
        }
        return order;
    }

    /** {@code count} whole numbers from 0 to high - 1 (PyTorch: {@code torch.randint(high, (count,), generator=g)}). */
    public synchronized int[] randint(int high, int count) {
        if (high < 1) {
            throw new IllegalArgumentException("the upper end must be at least 1: " + high);
        }
        int[] numbers = new int[count];
        for (int i = 0; i < count; i++) {
            numbers[i] = (int) ((random() & 0xFFFFFFFFL) % high);
        }
        return numbers;
    }

    /**
     * {@code count} whole numbers from low (included) to high (not included), as PyTorch's
     * {@code torch.randint(low, high, (count,), generator=g)}: 32 random bits a number when high - low is below 2^32,
     * else 64.
     */
    public synchronized long[] randint(long low, long high, int count) {
        if (high <= low) {
            throw new IllegalArgumentException("randint needs low < high: " + low + ", " + high);
        }
        long span = high - low;
        long[] numbers = new long[count];
        for (int i = 0; i < count; i++) {
            long bits = span > 0 && span < 1L << 32 ? random() & 0xFFFFFFFFL : random64();
            numbers[i] = low + Long.remainderUnsigned(bits, span);
        }
        return numbers;
    }

    /**
     * {@code count} picks of a position, each position as likely as its weight is big
     * (PyTorch: {@code torch.multinomial(weights, count, replacement, generator=g)} on 64-bit weights). Without
     * replacement no position is picked twice, so count can be at most the number of weights above 0.
     */
    public synchronized int[] multinomial(double[] weights, int count, boolean replacement) {
        double sum = 0;
        int positive = 0;
        for (double weight : weights) {
            if (!(weight >= 0) || Double.isInfinite(weight)) {
                throw new IllegalArgumentException("a weight must be a number that is not negative: " + weight);
            }
            sum += weight;
            positive += weight > 0 ? 1 : 0;
        }
        if (count < 0 || !(sum > 0) || !replacement && count > positive) {
            throw new IllegalArgumentException("cannot pick " + count + " from " + positive + " weights above 0"
                                               + (replacement ? "" : " without replacement"));
        }
        return replacement ? withReplacement(weights, sum, count) : withoutReplacement(weights, count);
    }

    /** Each pick: a number from 0 to 1, looked up in the running sums of the weights. */
    private int[] withReplacement(double[] weights, double sum, int count) {
        double[] upTo = new double[weights.length];
        double running = 0;
        for (int i = 0; i < weights.length; i++) {
            running += weights[i];
            upTo[i] = running;
        }
        for (int i = 0; i < upTo.length; i++) {
            upTo[i] /= sum;
        }
        int[] picks = new int[count];
        for (int p = 0; p < count; p++) {
            double u = nextDouble();
            int left = 0;
            int right = upTo.length;
            while (right > left) {
                int middle = left + (right - left) / 2;
                if (upTo[middle] < u) {
                    left = middle + 1;
                } else {
                    right = middle;
                }
            }
            picks[p] = left;
        }
        return picks;
    }

    /** PyTorch's way: divide every weight by a random waiting time and take the biggest results. */
    private int[] withoutReplacement(double[] weights, int count) {
        double[] score = new double[weights.length];
        Integer[] byScore = new Integer[weights.length];
        for (int i = 0; i < weights.length; i++) {
            score[i] = weights[i] / -Math.log1p(-nextDouble());
            byScore[i] = i;
        }
        Arrays.sort(byScore, (a, b) -> Double.compare(score[b], score[a]));
        int[] picks = new int[count];
        for (int p = 0; p < count; p++) {
            picks[p] = byScore[p];
        }
        return picks;
    }
}
