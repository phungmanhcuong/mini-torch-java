package minitorch;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Ways to make tensors, and the switches that PyTorch keeps on the {@code torch} module: {@code torch.zeros},
 * {@code torch.randn}, {@code torch.cat}, {@code torch.no_grad()}, {@code torch.manual_seed}.
 *
 * <p>Random numbers: the same seed gives the same numbers on every run of this library, but not the numbers PyTorch
 * gives for that seed: the two use different generators.
 */
public final class Torch {
    private static Random generator = new Random(0);

    private Torch() {
    }

    /** A tensor of these numbers, row after row, in this shape. The array is copied. */
    public static Tensor tensor(float[] data, int... shape) {
        return new Tensor(data.clone(), shape);
    }

    /** One number, shape () (PyTorch: {@code torch.tensor(5.0)}). Mind: {@code Torch.tensor(5f)} has shape (1). */
    public static Tensor scalar(double value) {
        return Tensor.scalar((float) value);
    }

    /** A tensor with one axis: {@code Torch.tensor(1f, 2f)} is PyTorch's {@code torch.tensor([1., 2.])}. */
    public static Tensor tensor(float... data) {
        return new Tensor(data.clone(), data.length);
    }

    /** A table: every row must be as long as the first. */
    public static Tensor tensor(float[][] rows) {
        int columns = rows.length == 0 ? 0 : rows[0].length;
        float[] data = new float[rows.length * columns];
        for (int r = 0; r < rows.length; r++) {
            if (rows[r].length != columns) {
                throw new IllegalArgumentException("row " + r + " has " + rows[r].length + " numbers, row 0 has "
                                                   + columns);
            }
            System.arraycopy(rows[r], 0, data, r * columns, columns);
        }
        return new Tensor(data, rows.length, columns);
    }

    /**
     * A FLOAT64 tensor of these numbers in this shape; without a shape, one axis. The array is copied. (Java's
     * {@code double} is PyTorch's float64; PyTorch itself makes float32 from Python numbers unless asked.)
     */
    public static Tensor tensor(double[] data, int... shape) {
        return Tensor.ofWide(data.clone(), DType.FLOAT64, shapeOr(shape, data.length));
    }

    /** An INT64 tensor of these whole numbers in this shape; without a shape, one axis. */
    public static Tensor tensor(long[] data, int... shape) {
        double[] values = new double[data.length];
        for (int i = 0; i < values.length; i++) {
            values[i] = data[i];
        }
        return Tensor.ofWide(values, DType.INT64, shapeOr(shape, data.length));
    }

    /** An INT64 tensor of these whole numbers in this shape; without a shape, one axis. */
    public static Tensor tensor(int[] data, int... shape) {
        double[] values = new double[data.length];
        for (int i = 0; i < values.length; i++) {
            values[i] = data[i];
        }
        return Tensor.ofWide(values, DType.INT64, shapeOr(shape, data.length));
    }

    /** A BOOL tensor of these in this shape; without a shape, one axis. */
    public static Tensor tensor(boolean[] data, int... shape) {
        double[] values = new double[data.length];
        for (int i = 0; i < values.length; i++) {
            values[i] = data[i] ? 1.0 : 0.0;
        }
        return Tensor.ofWide(values, DType.BOOL, shapeOr(shape, data.length));
    }

    /** One number of any kind, shape () (PyTorch: {@code torch.tensor(5, dtype=torch.int64)}). */
    public static Tensor scalar(double value, DType kind) {
        return Tensor.ofWide(new double[] {kind.cast(value)}, kind, Shape.of());
    }

    private static Shape shapeOr(int[] shape, int length) {
        return shape.length == 0 ? Shape.of(length) : Shape.of(shape);
    }

    public static Tensor zeros(int... shape) {
        return Tensor.zeros(shape);
    }

    public static Tensor ones(int... shape) {
        return full(shape, 1.0);
    }

    /** Every number the same: {@code Torch.full(new int[] {2, 3}, 5.0)} (PyTorch: {@code torch.full((2, 3), 5.0)}). */
    public static Tensor full(int[] shape, double value) {
        Tensor filled = Tensor.zeros(shape);
        Arrays.fill(filled.data(), (float) value);
        return filled;
    }

    /** 0, 1, 2, ..., end - 1. */
    public static Tensor arange(int end) {
        if (end < 0) {
            throw new IllegalArgumentException("arange counts up from 0, so the end cannot be negative: " + end);
        }
        float[] data = new float[end];
        for (int i = 0; i < data.length; i++) {
            data[i] = i;
        }
        return new Tensor(data, data.length);
    }

    /** Random numbers from the bell curve with mean 0 and spread 1. */
    public static synchronized Tensor randn(int... shape) {
        Tensor random = Tensor.zeros(shape);
        float[] data = random.data();
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) generator.nextGaussian();
        }
        return random;
    }

    /** Random numbers spread evenly from 0 (included) to 1 (not included). */
    public static synchronized Tensor rand(int... shape) {
        Tensor random = Tensor.zeros(shape);
        float[] data = random.data();
        for (int i = 0; i < data.length; i++) {
            data[i] = generator.nextFloat();
        }
        return random;
    }

    /** 0, 1, ..., n - 1 in a random order, as whole numbers (PyTorch: {@code torch.randperm(n)}, a tensor there). */
    public static synchronized int[] randperm(int n) {
        int[] order = new int[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        for (int i = n - 1; i > 0; i--) {  // Fisher-Yates: every order is equally likely
            int j = generator.nextInt(i + 1);
            int kept = order[i];
            order[i] = order[j];
            order[j] = kept;
        }
        return order;
    }

    /**
     * Restart the random numbers: the same seed gives the same numbers again. It also restarts {@link Generator#global()},
     * which the data loader, the samplers and {@code randomSplit} use, so their orders are PyTorch's for this seed.
     */
    public static synchronized void manualSeed(long seed) {
        generator = new Random(seed);
        Generator.global().manualSeed(seed);
    }

    /** a where the condition is true, b where it is false, all three broadcast together. */
    public static Tensor where(Tensor condition, Tensor a, Tensor b) {
        return a.where(condition, b);
    }

    /** A plain number to the power of each number of a tensor (PyTorch: {@code 2.0 ** x}). */
    public static Tensor pow(double base, Tensor exponent) {
        return MathOps.powOfNumber(base, exponent);
    }

    /** Tensors joined along their first axis. */
    public static Tensor cat(List<Tensor> tensors) {
        return Tensor.cat(tensors, 0);
    }

    /** Tensors of one shape put side by side along a new first axis. */
    public static Tensor stack(List<Tensor> tensors) {
        return stack(tensors, 0);
    }

    /** Tensors joined along an axis they already have. */
    public static Tensor cat(List<Tensor> tensors, int dim) {
        return Tensor.cat(tensors, dim);
    }

    /** Tensors of one shape put side by side along a new axis: three of shape (4) stacked at 0 give (3, 4). */
    public static Tensor stack(List<Tensor> tensors, int dim) {
        List<Tensor> wider = new ArrayList<>();
        for (Tensor tensor : tensors) {
            wider.add(tensor.unsqueeze(dim));
        }
        return Tensor.cat(wider, dim);
    }

    /**
     * Switches gradients off until it is closed: {@code try (var off = Torch.noGrad()) { ... }}. Used for testing a
     * model and for changing weights by hand.
     */
    public static Tensor.NoGrad noGrad() {
        return new Tensor.NoGrad();
    }

    // ----- making tensors of any kind; random numbers from the shared generator or a Generator of one's own

    /** The shared generator, as it is now ({@link #manualSeed} replaces it). */
    static synchronized Random shared() {
        return generator;
    }

    public static Tensor zeros(int[] shape, DType kind) {
        return Creation.full(Shape.of(shape), 0.0, kind);
    }

    public static Tensor ones(int[] shape, DType kind) {
        return Creation.full(Shape.of(shape), 1.0, kind);
    }

    /** Every number the same, as {@code kind} (PyTorch: {@code torch.full(shape, value, dtype=)}). */
    public static Tensor full(int[] shape, double value, DType kind) {
        return Creation.full(Shape.of(shape), value, kind);
    }

    /** Zeros of the shape and kind of x (PyTorch: {@code torch.zeros_like(x)}). */
    public static Tensor zerosLike(Tensor x) {
        return Creation.full(x.shape(), 0.0, x.dtype());
    }

    public static Tensor onesLike(Tensor x) {
        return Creation.full(x.shape(), 1.0, x.dtype());
    }

    public static Tensor fullLike(Tensor x, double value) {
        return Creation.full(x.shape(), value, x.dtype());
    }

    public static Tensor randLike(Tensor x) {
        return Creation.rand(shared(), x.shape(), x.dtype());
    }

    public static Tensor randnLike(Tensor x) {
        return Creation.randn(shared(), x.shape(), x.dtype());
    }

    /** start, start + step, ... up to (not including) end, as FLOAT32 (PyTorch: {@code torch.arange(0., 1., .1)}). */
    public static Tensor arange(double start, double end, double step) {
        return Creation.arange(start, end, step, DType.FLOAT32);
    }

    /** {@link #arange(double, double, double)} as another kind: INT64 for PyTorch's {@code torch.arange(2, 9, 3)}. */
    public static Tensor arange(double start, double end, double step, DType kind) {
        return Creation.arange(start, end, step, kind);
    }

    /** {@code steps} numbers evenly from start to end, both included (PyTorch: {@code torch.linspace}). */
    public static Tensor linspace(double start, double end, int steps) {
        return Creation.linspace(start, end, steps, DType.FLOAT32);
    }

    public static Tensor linspace(double start, double end, int steps, DType kind) {
        return Creation.linspace(start, end, steps, kind);
    }

    /** base to the power of {@code steps} numbers evenly from start to end (PyTorch: {@code torch.logspace}). */
    public static Tensor logspace(double start, double end, int steps, double base) {
        return Creation.logspace(start, end, steps, base, DType.FLOAT32);
    }

    /** The n by n identity table (PyTorch: {@code torch.eye(n)}). */
    public static Tensor eye(int n) {
        return Creation.eye(n, n, DType.FLOAT32);
    }

    public static Tensor eye(int n, int m) {
        return Creation.eye(n, m, DType.FLOAT32);
    }

    public static Tensor eye(int n, int m, DType kind) {
        return Creation.eye(n, m, kind);
    }

    /** {@link #rand(int...)} as FLOAT32 or FLOAT64; FLOAT64 draws 64-bit numbers. */
    public static Tensor rand(int[] shape, DType kind) {
        return Creation.rand(shared(), Shape.of(shape), kind);
    }

    public static Tensor randn(int[] shape, DType kind) {
        return Creation.randn(shared(), Shape.of(shape), kind);
    }

    /** {@link #rand(int...)} from a generator of one's own (PyTorch: {@code torch.rand(shape, generator=g)}). */
    public static Tensor rand(Generator g, int... shape) {
        return Creation.rand(g.javaRandom(), Shape.of(shape), DType.FLOAT32);
    }

    public static Tensor randn(Generator g, int... shape) {
        return Creation.randn(g.javaRandom(), Shape.of(shape), DType.FLOAT32);
    }

    /** Whole numbers evenly from low (included) to high (not included), as INT64 (PyTorch: {@code torch.randint}). */
    public static Tensor randint(long low, long high, int... shape) {
        return Creation.randint(shared(), low, high, Shape.of(shape));
    }

    /** PyTorch's numbers for g's seed ({@code torch.randint(low, high, shape, generator=g)}). */
    public static Tensor randint(Generator g, long low, long high, int... shape) {
        return Creation.randint(g, low, high, Shape.of(shape));
    }

    /** PyTorch's order for g's seed ({@code torch.randperm(n, generator=g)}). */
    public static int[] randperm(Generator g, int n) {
        return g.randperm(n);
    }

    /** From the bell curve with this mean and spread (PyTorch: {@code torch.normal(mean, std, size)}). */
    public static Tensor normal(double mean, double std, int... shape) {
        return Creation.normal(shared(), mean, std, Shape.of(shape), DType.FLOAT32);
    }

    public static Tensor normal(Generator g, double mean, double std, int... shape) {
        return Creation.normal(g.javaRandom(), mean, std, Shape.of(shape), DType.FLOAT32);
    }

    /** 1 with probability p, 0 otherwise, for each number p (PyTorch: {@code torch.bernoulli(p)}). */
    public static Tensor bernoulli(Tensor p) {
        return Creation.bernoulli(shared(), p);
    }

    public static Tensor bernoulli(Generator g, Tensor p) {
        return Creation.bernoulli(g.javaRandom(), p);
    }

    /** n places drawn from each row, in proportion to the weights (PyTorch: {@code torch.multinomial}); INT64. */
    public static Tensor multinomial(Tensor weights, int n, boolean replacement) {
        return Creation.multinomial(shared(), weights, n, replacement);
    }

    /** PyTorch's picks for g's seed, row after row ({@code torch.multinomial(w, n, replacement, generator=g)}). */
    public static Tensor multinomial(Generator g, Tensor weights, int n, boolean replacement) {
        return Creation.multinomial(g, weights, n, replacement);
    }

    /**
     * Einstein sums, as PyTorch's {@code torch.einsum("bij,bjk->bik", a, b)}: letters name axes, a letter in two
     * inputs joins them, a letter missing from the output is summed over, "..." stands for the unnamed axes.
     */
    public static Tensor einsum(String equation, Tensor... inputs) {
        return Products.einsum(equation, inputs);
    }

    /** Gradients switched on in this thread until closed, also inside noGrad() (PyTorch: torch.enable_grad()). */
    public static GradMode enableGrad() {
        return new GradMode(true);
    }

    /**
     * Gradients on or off in this thread (PyTorch: {@code torch.set_grad_enabled(mode)}): it stays so until the
     * returned GradMode is closed, which puts back what was there.
     */
    public static GradMode setGradEnabled(boolean on) {
        return new GradMode(on);
    }

    /** Whether operations in this thread record what backward() needs (PyTorch: torch.is_grad_enabled()). */
    public static boolean isGradEnabled() {
        return GradMode.isEnabled();
    }
}
