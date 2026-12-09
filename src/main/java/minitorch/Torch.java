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
