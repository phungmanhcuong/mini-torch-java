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

    /** Restart the random numbers: the same seed gives the same numbers again. */
    public static synchronized void manualSeed(long seed) {
        generator = new Random(seed);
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
}
