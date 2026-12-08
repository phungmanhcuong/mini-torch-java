package minitorch.nn;

import java.util.List;

/** Helpers for training (PyTorch: {@code torch.nn.utils}). */
public final class Utils {
    private Utils() {
    }

    /**
     * Scales all the gradients down together, to the length {@code maxNorm}, when their overall length (the square
     * root of the sum of every squared gradient number) is above it; returns the length before scaling. (The scale is
     * maxNorm / (length + 0.000001), as in PyTorch, so a length within a millionth below maxNorm is touched too.)
     * (PyTorch: {@code clip_grad_norm_}). One huge gradient then cannot throw the weights far away.
     */
    public static float clipGradNorm(List<Parameter> parameters, double maxNorm) {
        double squares = 0;
        for (Parameter parameter : parameters) {
            if (parameter.grad() != null) {
                for (float g : parameter.grad().data()) {
                    squares += (double) g * g;
                }
            }
        }
        double norm = Math.sqrt(squares);
        double scale = maxNorm / (norm + 1e-6);  // PyTorch adds the same tiny number, so a length of 0 divides safely
        if (!(scale >= 1.0)) {  // also when the length is a NaN: then every gradient becomes a NaN, as in PyTorch
            for (Parameter parameter : parameters) {
                if (parameter.grad() != null) {
                    float[] g = parameter.grad().data();
                    for (int i = 0; i < g.length; i++) {
                        g[i] = (float) (g[i] * scale);
                    }
                }
            }
        }
        return (float) norm;
    }
}
