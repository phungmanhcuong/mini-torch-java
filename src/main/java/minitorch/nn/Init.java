package minitorch.nn;

import java.util.Arrays;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * Starting numbers for weights (PyTorch: {@code torch.nn.init}). Each method fills a tensor in place and returns
 * it. The random numbers come from the generator that {@link Torch#manualSeed} restarts.
 */
public final class Init {
    private Init() {
    }

    /** Random numbers spread evenly from low to high. */
    public static <T extends Tensor> T uniform(T tensor, double low, double high) {
        if (!(low <= high)) {
            throw new IllegalArgumentException("uniform needs low <= high; got " + low + " and " + high);
        }
        float[] random = Torch.rand(tensor.shape().sizes()).data();
        float[] data = tensor.data();
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) (low + (high - low) * random[i]);
        }
        return tensor;
    }

    /** Random numbers from the bell curve with this mean and spread (standard deviation). */
    public static <T extends Tensor> T normal(T tensor, double mean, double std) {
        if (!(std >= 0)) {
            throw new IllegalArgumentException("the spread cannot be negative: " + std);
        }
        float[] random = Torch.randn(tensor.shape().sizes()).data();
        float[] data = tensor.data();
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) (mean + std * random[i]);
        }
        return tensor;
    }

    /** Every number the same. */
    public static <T extends Tensor> T constant(T tensor, double value) {
        Arrays.fill(tensor.data(), (float) value);
        return tensor;
    }
}
