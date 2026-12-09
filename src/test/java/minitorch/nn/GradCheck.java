package minitorch.nn;

import static org.junit.jupiter.api.Assertions.fail;

import java.util.List;
import java.util.function.Supplier;

import minitorch.Tensor;

/**
 * Checks gradients the slow, sure way: move one input number a little up and a little down, and see how much the
 * result moves (central finite differences). The "loss" is sum(result * weights). The calculation itself runs in
 * 32-bit floats, the only number type of this library; the sums and the differences are kept in 64-bit numbers.
 *
 * <p>The step is 0.01: with 32-bit results a smaller step would drown in rounding. The gradient must then agree to
 * half a percent (of itself, or of 1 when it is smaller): far looser than the comparison with PyTorch's gradients,
 * but it does not depend on PyTorch, and a wrong formula is off by much more.
 */
final class GradCheck {
    static final double STEP = 1e-2;
    static final double ALLOWED = 5e-3;
    /** Above this many numbers, only every few are moved: enough to catch a wrong formula, and fast. */
    private static final int MOST = 300;

    private GradCheck() {
    }

    /**
     * Fails unless the gradient of each leaf, as backward() gives it, agrees with the differences. {@code forward}
     * runs the calculation again from the leaves' current numbers.
     */
    static void check(String what, List<? extends Tensor> leaves, Supplier<Tensor> forward, Tensor weights) {
        leaves.forEach(Tensor::zeroGrad);
        forward.get().mul(weights).sum().backward();
        for (int l = 0; l < leaves.size(); l++) {
            Tensor leaf = leaves.get(l);
            float[] data = leaf.data();
            float[] grad = leaf.grad() == null ? new float[data.length] : leaf.grad().data().clone();
            int stride = Math.max(1, data.length / MOST);
            for (int i = 0; i < data.length; i += stride) {
                float kept = data[i];
                data[i] = (float) (kept + STEP);
                double above = loss(forward, weights);
                float up = data[i];
                data[i] = (float) (kept - STEP);
                double below = loss(forward, weights);
                double slope = (above - below) / ((double) up - data[i]);
                data[i] = kept;
                if (!(Math.abs(slope - grad[i]) <= ALLOWED * Math.max(1.0, Math.abs(slope)))) {
                    fail(what + ": leaf " + l + ", number " + i + ": backward() gives " + grad[i]
                         + ", the differences give " + slope);
                }
            }
        }
    }

    private static double loss(Supplier<Tensor> forward, Tensor weights) {
        float[] out = forward.get().data();
        float[] w = weights.data();
        double sum = 0;
        for (int i = 0; i < out.length; i++) {
            sum += (double) out[i] * w[i];
        }
        return sum;
    }
}
