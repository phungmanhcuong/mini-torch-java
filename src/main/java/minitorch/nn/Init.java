package minitorch.nn;

import java.util.Arrays;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * Starting numbers for weights (PyTorch: {@code torch.nn.init}). Each method fills a tensor in place and returns
 * it. The random numbers come from the generator that {@link Torch#manualSeed} restarts.
 */
public final class Init {
    /** Which count a Kaiming start divides by: the inputs of one output number, or the outputs fed by one input. */
    public enum FanMode { FAN_IN, FAN_OUT }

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

    /** Every number 0 (PyTorch: {@code init.zeros_}). */
    public static <T extends Tensor> T zeros(T tensor) {
        return constant(tensor, 0.0);
    }

    /** Every number 1 (PyTorch: {@code init.ones_}). */
    public static <T extends Tensor> T ones(T tensor) {
        return constant(tensor, 1.0);
    }

    /**
     * The scale that keeps the spread of the numbers steady through a layer followed by this activation (PyTorch:
     * {@code init.calculate_gain}): 1 for "linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d",
     * "conv_transpose2d", "conv_transpose3d" and "sigmoid"; 5/3 for "tanh"; sqrt(2) for "relu"; sqrt(2 / (1 +
     * slope^2)) for "leaky_relu", where {@code param} is the slope for negative numbers; 3/4 for "selu".
     */
    public static double calculateGain(String nonlinearity, double param) {
        switch (nonlinearity) {
            case "linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d",
                 "conv_transpose3d", "sigmoid":
                return 1.0;
            case "tanh":
                return 5.0 / 3.0;
            case "relu":
                return Math.sqrt(2.0);
            case "leaky_relu":
                return Math.sqrt(2.0 / (1.0 + param * param));
            case "selu":
                return 0.75;
            default:
                throw new IllegalArgumentException("no gain is known for the activation \"" + nonlinearity + "\"");
        }
    }

    /** {@link #calculateGain(String, double)} with PyTorch's default slope for "leaky_relu", 0.01. */
    public static double calculateGain(String nonlinearity) {
        return calculateGain(nonlinearity, 0.01);
    }

    /**
     * {fan in, fan out} of a weight, as PyTorch counts them: for the shape (out, in, ...) with k numbers in the
     * axes after the first two (the window of a convolution; 1 for a Linear layer), fan in is in * k, the inputs
     * that one output number adds up, and fan out is out * k. A weight needs at least two axes.
     */
    public static int[] fans(Tensor tensor) {
        if (tensor.dim() < 2) {
            throw new IllegalArgumentException("fan in and fan out need a weight with at least two axes; got "
                                               + tensor.shape());
        }
        int window = tensor.numel() / Math.max(1, tensor.size(0) * tensor.size(1));
        return new int[] {tensor.size(1) * window, tensor.size(0) * window};
    }

    /**
     * Glorot's start, spread evenly: between -a and a with a = gain * sqrt(6 / (fan in + fan out)) (PyTorch:
     * {@code init.xavier_uniform_}). The spread of the numbers then stays about the same going forward through
     * the layer and going back.
     */
    public static <T extends Tensor> T xavierUniform(T tensor, double gain) {
        int[] fans = fans(tensor);
        double bound = gain * Math.sqrt(6.0 / (fans[0] + fans[1]));
        return uniform(tensor, -bound, bound);
    }

    public static <T extends Tensor> T xavierUniform(T tensor) {
        return xavierUniform(tensor, 1.0);
    }

    /** Glorot's start from the bell curve: spread gain * sqrt(2 / (fan in + fan out)) (PyTorch: {@code init.xavier_normal_}). */
    public static <T extends Tensor> T xavierNormal(T tensor, double gain) {
        int[] fans = fans(tensor);
        return normal(tensor, 0.0, gain * Math.sqrt(2.0 / (fans[0] + fans[1])));
    }

    public static <T extends Tensor> T xavierNormal(T tensor) {
        return xavierNormal(tensor, 1.0);
    }

    /** The spread of He's start: gain / sqrt(fan), with the gain of the activation that follows the layer. */
    private static double kaimingStd(Tensor tensor, double a, FanMode mode, String nonlinearity) {
        int[] fans = fans(tensor);
        int fan = mode == FanMode.FAN_IN ? fans[0] : fans[1];
        if (fan == 0) {
            throw new IllegalArgumentException("a Kaiming start needs a fan above 0; the shape is " + tensor.shape());
        }
        return calculateGain(nonlinearity, a) / Math.sqrt(fan);
    }

    /**
     * He's start, spread evenly: between -b and b with b = sqrt(3) * gain / sqrt(fan) (PyTorch:
     * {@code init.kaiming_uniform_(tensor, a, mode, nonlinearity)}). Made for layers followed by relu, which
     * sets half the numbers to 0: the gain makes up for it. {@code a} is the slope for negative numbers when the
     * activation is "leaky_relu".
     */
    public static <T extends Tensor> T kaimingUniform(T tensor, double a, FanMode mode, String nonlinearity) {
        double bound = Math.sqrt(3.0) * kaimingStd(tensor, a, mode, nonlinearity);
        return uniform(tensor, -bound, bound);
    }

    /** PyTorch's defaults: a = 0, fan in, "leaky_relu" (which with a = 0 is relu). */
    public static <T extends Tensor> T kaimingUniform(T tensor) {
        return kaimingUniform(tensor, 0.0, FanMode.FAN_IN, "leaky_relu");
    }

    /** He's start from the bell curve: spread gain / sqrt(fan) (PyTorch: {@code init.kaiming_normal_}). */
    public static <T extends Tensor> T kaimingNormal(T tensor, double a, FanMode mode, String nonlinearity) {
        return normal(tensor, 0.0, kaimingStd(tensor, a, mode, nonlinearity));
    }

    public static <T extends Tensor> T kaimingNormal(T tensor) {
        return kaimingNormal(tensor, 0.0, FanMode.FAN_IN, "leaky_relu");
    }

    /**
     * Numbers from the bell curve with this mean and spread, but only those between a and b (PyTorch:
     * {@code init.trunc_normal_}). As in PyTorch: an evenly spread number between the curve's shares below a and
     * below b is turned back into the place on the curve that has that share below it.
     */
    public static <T extends Tensor> T truncNormal(T tensor, double mean, double std, double a, double b) {
        if (!(std > 0) || !(a < b)) {
            throw new IllegalArgumentException("truncNormal needs a spread above 0 and a < b; got the spread " + std
                                               + " and the limits " + a + ", " + b);
        }
        double low = 2.0 * Erf.normalCdf((a - mean) / std) - 1.0;
        double high = 2.0 * Erf.normalCdf((b - mean) / std) - 1.0;
        float[] random = Torch.rand(tensor.shape().sizes()).data();
        float[] data = tensor.data();
        for (int i = 0; i < data.length; i++) {
            double value = mean + std * Math.sqrt(2.0) * Erf.erfinv(low + (high - low) * random[i]);
            data[i] = (float) Math.min(b, Math.max(a, value));
        }
        return tensor;
    }

    /** PyTorch's defaults: mean 0, spread 1, cut at -2 and 2. */
    public static <T extends Tensor> T truncNormal(T tensor) {
        return truncNormal(tensor, 0.0, 1.0, -2.0, 2.0);
    }

    /**
     * Rows (or columns) of length 1 that stand at right angles to each other, times {@code gain} (PyTorch:
     * {@code init.orthogonal_}). The weight is read as a table (first axis, everything else); such a table keeps the
     * length of what passes through it, which helps deep and recurrent models.
     *
     * <p>How: a table of bell-curve numbers is made, and its columns are straightened one after the other: each
     * loses its share along the columns before it, then is scaled to length 1 (Gram-Schmidt, done twice per column
     * to wash out rounding). PyTorch gets the same kind of table from a QR decomposition with the signs fixed.
     */
    public static <T extends Tensor> T orthogonal(T tensor, double gain) {
        if (tensor.dim() < 2) {
            throw new IllegalArgumentException("orthogonal needs a weight with at least two axes; got "
                                               + tensor.shape());
        }
        if (tensor.numel() == 0) {
            return tensor;
        }
        int rows = tensor.size(0);
        int columns = tensor.numel() / rows;
        int tall = Math.max(rows, columns);   // the columns to straighten have this length
        int wide = Math.min(rows, columns);   // and there are this many of them
        float[] random = Torch.randn(tall, wide).data();
        double[][] column = new double[wide][tall];
        for (int c = 0; c < wide; c++) {
            for (int r = 0; r < tall; r++) {
                column[c][r] = random[r * wide + c];
            }
            straighten(column, c);
        }
        float[] data = tensor.data();
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) {  // a wide table gets the straightened columns as its rows
                data[r * columns + c] = (float) (gain * (rows >= columns ? column[c][r] : column[r][c]));
            }
        }
        return tensor;
    }

    public static <T extends Tensor> T orthogonal(T tensor) {
        return orthogonal(tensor, 1.0);
    }

    /** Takes from column c its share along every column before it (twice), then scales it to length 1. */
    private static void straighten(double[][] column, int c) {
        double[] own = column[c];
        for (int pass = 0; pass < 2; pass++) {
            for (int before = 0; before < c; before++) {
                double share = dot(own, column[before]);
                for (int r = 0; r < own.length; r++) {
                    own[r] -= share * column[before][r];
                }
            }
        }
        double length = Math.sqrt(dot(own, own));
        for (int r = 0; r < own.length; r++) {
            own[r] /= length;
        }
    }

    private static double dot(double[] a, double[] b) {
        double sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }
}
