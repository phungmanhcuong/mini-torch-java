package minitorch.nn;

import java.util.List;
import minitorch.Rows;
import minitorch.Threads;

/** Helpers for training (PyTorch: {@code torch.nn.utils}). */
public final class Utils {
    private static final int PIECE = 4096;  // numbers added up in one go: short enough for 32-bit running sums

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
                // In pieces of a fixed size, each added up on its own and the pieces then in order: on all
                // threads, with the same result for any number of them.
                float[] g = parameter.grad().data();
                double[] pieces = new double[(g.length + PIECE - 1) / PIECE];
                Threads.parallelFor(pieces.length, 8, (start, end) -> {
                    for (int piece = start; piece < end; piece++) {
                        int at = piece * PIECE;
                        pieces[piece] = Rows.dot(g, at, g, at, Math.min(PIECE, g.length - at));
                    }
                });
                for (double piece : pieces) {
                    squares += piece;
                }
            }
        }
        double norm = Math.sqrt(squares);
        double scale = maxNorm / (norm + 1e-6);  // PyTorch adds the same tiny number, so a length of 0 divides safely
        if (!(scale >= 1.0)) {  // also when the length is a NaN: then every gradient becomes a NaN, as in PyTorch
            for (Parameter parameter : parameters) {
                if (parameter.grad() != null) {
                    float[] g = parameter.grad().data();
                    Threads.parallelFor(g.length, Threads.PIECE, (start, end) -> {
                        for (int i = start; i < end; i++) {
                            g[i] = (float) (g[i] * scale);
                        }
                    });
                }
            }
        }
        return (float) norm;
    }
}
