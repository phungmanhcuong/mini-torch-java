package minitorch.optim;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.nn.Parameter;

/**
 * Adadelta: a step whose size comes from the sizes of the recent steps and the recent gradients, so it needs no
 * learning rate of its own; lr only scales it, 1 by default (PyTorch: {@code torch.optim.Adadelta}):
 *
 * <pre>
 * v = rho * v + (1 - rho) * gradient * gradient
 * move = sqrt(u + eps) / sqrt(v + eps) * gradient
 * u = rho * u + (1 - rho) * move * move
 * weight = weight - lr * move
 * </pre>
 *
 * A group's settings, by PyTorch's names: lr, rho, eps, weight_decay, maximize.
 */
public class Adadelta extends Optimizer {
    private static final String RHO = "rho";
    private static final String EPS = "eps";
    private static final String WEIGHT_DECAY = "weight_decay";

    /** PyTorch's defaults, the learning rate too: 1. */
    public Adadelta(List<Parameter> parameters) {
        this(parameters, 1.0);
    }

    /** PyTorch's defaults: rho 0.9, eps 1e-6, no weight decay. */
    public Adadelta(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.9, 1e-6, 0.0);
    }

    /** Every setting, in PyTorch's order. */
    public Adadelta(List<Parameter> parameters, double lr, double rho, double eps, double weightDecay) {
        super(parameters, lr, defaults(rho, eps, weightDecay));
    }

    private static Map<String, Object> defaults(double rho, double eps, double weightDecay) {
        if (!(rho >= 0 && rho <= 1) || !(eps >= 0) || !(weightDecay >= 0)) {
            throw new IllegalArgumentException("rho must be from 0 to 1, eps and weight decay not negative: " + rho
                                               + ", " + eps + ", " + weightDecay);
        }
        Map<String, Object> defaults = new LinkedHashMap<>();
        defaults.put(RHO, rho);
        defaults.put(EPS, eps);
        defaults.put(WEIGHT_DECAY, weightDecay);
        return defaults;
    }

    @Override
    public void step() {
        eachWithGradient((group, w, g, state) -> {
            double rate = group.lr();
            double rho = group.get(RHO);
            double eps = group.get(EPS);
            double weightDecay = group.get(WEIGHT_DECAY);
            count(state);
            float[] squares = buffer(state, "square_avg", w.length);
            float[] moves = buffer(state, "acc_delta", w.length);
            for (int i = 0; i < w.length; i++) {
                double slope = weightDecay != 0.0 ? g[i] + weightDecay * w[i] : g[i];
                squares[i] = (float) (rho * squares[i] + (1.0 - rho) * slope * slope);
                double move = Math.sqrt(moves[i] + eps) / Math.sqrt(squares[i] + eps) * slope;
                moves[i] = (float) (rho * moves[i] + (1.0 - rho) * move * move);
                w[i] = (float) (w[i] - rate * move);
            }
        });
    }
}
