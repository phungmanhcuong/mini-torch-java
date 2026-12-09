package minitorch.nn;

import java.util.function.DoubleUnaryOperator;

import minitorch.Tensor;

/**
 * Activations that work on each number on its own: y = f(x), with the slope f'(x) for the way back. The formulas
 * are worked out with 64-bit numbers and stored as 32-bit ones.
 */
final class Elementwise {
    private static final double ROOT_2_OVER_PI = Math.sqrt(2.0 / Math.PI);
    private static final double GELU_CUBE = 0.044715;

    /** The slope of an activation at x, where it gave y. */
    interface Slope {
        double at(double x, double y);
    }

    private Elementwise() {
    }

    /** y = f(x) for every number; on the way back each gradient number is multiplied by the slope there. */
    static Tensor apply(Tensor input, DoubleUnaryOperator f, Slope slope) {
        float[] x = input.data();
        float[] y = new float[x.length];
        for (int i = 0; i < y.length; i++) {
            y[i] = (float) f.applyAsDouble(x[i]);
        }
        return Tensor.result(y, input.shape(), new Tensor[] {input}, g -> {
            float[] back = new float[g.length];
            for (int i = 0; i < back.length; i++) {
                double s = slope.at(x[i], y[i]);
                back[i] = s == 0.0 ? 0f : (float) (g[i] * s);  // not g * 0: an infinite gradient would give a NaN
            }
            return new float[][] {back};
        });
    }

    private static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    /** log(1 + e^x) without overflow: for a big x it is x plus a tiny rest. */
    private static double softplus(double x) {
        return Math.max(x, 0.0) + Math.log1p(Math.exp(-Math.abs(x)));
    }

    /** x times the share of the standard bell curve below x; the slope is that share plus x times the curve's height. */
    static Tensor gelu(Tensor x) {
        return apply(x, v -> v * Erf.normalCdf(v),
                     (v, y) -> Erf.normalCdf(v) + v * Math.exp(-0.5 * v * v) / Math.sqrt(2.0 * Math.PI));
    }

    /** The older, cheaper GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))). */
    static Tensor geluTanh(Tensor x) {
        return apply(x, v -> 0.5 * v * (1.0 + Math.tanh(ROOT_2_OVER_PI * (v + GELU_CUBE * v * v * v))), (v, y) -> {
            double t = Math.tanh(ROOT_2_OVER_PI * (v + GELU_CUBE * v * v * v));
            return 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * ROOT_2_OVER_PI * (1.0 + 3.0 * GELU_CUBE * v * v);
        });
    }

    static Tensor leakyRelu(Tensor x, double negativeSlope) {
        return apply(x, v -> v > 0 ? v : negativeSlope * v, (v, y) -> v > 0 ? 1.0 : negativeSlope);
    }

    static Tensor elu(Tensor x, double alpha) {
        return apply(x, v -> v > 0 ? v : alpha * Math.expm1(v), (v, y) -> v > 0 ? 1.0 : alpha * Math.exp(v));
    }

    static Tensor softplus(Tensor x, double beta, double threshold) {
        return apply(x, v -> v * beta > threshold ? v : softplus(v * beta) / beta,
                     (v, y) -> v * beta > threshold ? 1.0 : sigmoid(v * beta));
    }

    /** x * tanh(log(1 + e^x)); the slope is tanh(sp) + x * (1 - tanh(sp)^2) * sigmoid(x), with sp = log(1 + e^x). */
    static Tensor mish(Tensor x) {
        return apply(x, v -> v * Math.tanh(softplus(v)), (v, y) -> {
            double t = Math.tanh(softplus(v));
            return t + v * (1.0 - t * t) * sigmoid(v);
        });
    }

    /** x * (x + 3) / 6 between -3 and 3, 0 below, x above; at the two corners PyTorch's slopes are 0 and 1. */
    static Tensor hardswish(Tensor x) {
        return apply(x, v -> {
            if (v <= -3) {
                return 0.0;
            }
            return v >= 3 ? v : v * (v + 3.0) / 6.0;
        }, (v, y) -> {
            if (v <= -3) {
                return 0.0;
            }
            return v >= 3 ? 1.0 : (2.0 * v + 3.0) / 6.0;
        });
    }
}
