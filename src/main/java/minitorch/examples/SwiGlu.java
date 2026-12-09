package minitorch.examples;

import minitorch.Rows;
import minitorch.Tensor;
import minitorch.Threads;

/**
 * SmolLM2's gate: silu(gate) * up, and its gradient, each in one pass over the numbers. Written out as
 * {@code gate.silu().mul(up)} it takes two passes forward and three backward, each with an array of its own.
 *
 * <p>The numbers are those of {@code gate.silu().mul(up)}, bit for bit: the same steps in the same order, with Java's
 * vector module ({@link VectorSwiGlu}) and without it. Gate and up of different shapes take the written-out path.
 */
final class SwiGlu {
    private SwiGlu() {
    }

    static Tensor apply(Tensor gate, Tensor up) {
        if (!gate.shape().equals(up.shape())) {
            return gate.silu().mul(up);
        }
        float[] x = gate.data();
        float[] u = up.data();
        float[] y = new float[x.length];
        boolean vectors = Rows.vectors();
        Threads.parallelFor(y.length, Threads.PIECE, (start, end) -> {
            if (vectors) {
                VectorSwiGlu.forward(x, u, y, start, end);
            } else {
                forward(x, u, y, start, end);
            }
        });
        return Tensor.result(y, gate.shape(), new Tensor[] {gate, up}, g -> {
            float[] forGate = new float[g.length];
            float[] forUp = new float[g.length];
            Threads.parallelFor(g.length, Threads.PIECE, (start, end) -> {
                if (vectors) {
                    VectorSwiGlu.backward(g, x, u, forGate, forUp, start, end);
                } else {
                    backward(g, x, u, forGate, forUp, start, end);
                }
            });
            return new float[][] {forGate, forUp};
        });
    }

    /** y = silu(x) * u, one number at a time, as {@code Tensor.silu} and {@code Tensor.mul} do it. */
    static void forward(float[] x, float[] u, float[] y, int start, int end) {
        for (int i = start; i < end; i++) {
            float silu = (float) (x[i] / (1.0 + Math.exp(-x[i])));
            y[i] = silu * u[i];
        }
    }

    /** The gradients of gate and up from the gradient g of the result, one number at a time. */
    static void backward(float[] g, float[] x, float[] u, float[] forGate, float[] forUp, int start, int end) {
        for (int i = start; i < end; i++) {
            float silu = (float) (x[i] / (1.0 + Math.exp(-x[i])));
            float throughSilu = g[i] * u[i];
            double s = 1.0 / (1.0 + Math.exp(-x[i]));
            forGate[i] = (float) (throughSilu * (s + x[i] * s * (1.0 - s)));
            forUp[i] = g[i] * silu;
        }
    }
}
