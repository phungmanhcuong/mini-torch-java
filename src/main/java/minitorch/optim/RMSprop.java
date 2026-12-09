package minitorch.optim;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.nn.Parameter;

/**
 * RMSprop: divides each weight's gradient by the usual size of its recent gradients, so every weight moves at about
 * the same speed (PyTorch: {@code torch.optim.RMSprop}):
 *
 * <pre>
 * v = alpha * v + (1 - alpha) * gradient * gradient
 * weight = weight - lr * gradient / (sqrt(v) + eps)
 * </pre>
 *
 * With {@code centered}, the average gradient is kept too and its square is taken off v first, which makes v the
 * spread of the gradients, not their size. With momentum, the divided gradients are summed into a velocity as in
 * {@link SGD}. A group's settings, by PyTorch's names: lr, alpha, eps, weight_decay, momentum, centered, maximize.
 */
public class RMSprop extends Optimizer {
    private static final String ALPHA = "alpha";
    private static final String EPS = "eps";
    private static final String WEIGHT_DECAY = "weight_decay";
    private static final String MOMENTUM = "momentum";
    private static final String CENTERED = "centered";

    /** PyTorch's defaults, the learning rate too: 0.01. */
    public RMSprop(List<Parameter> parameters) {
        this(parameters, 1e-2);
    }

    /** PyTorch's defaults: alpha 0.99, eps 1e-8, no weight decay, no momentum, not centered. */
    public RMSprop(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.99, 1e-8, 0.0, 0.0, false);
    }

    /** Every setting, in PyTorch's order. */
    public RMSprop(List<Parameter> parameters, double lr, double alpha, double eps, double weightDecay,
                   double momentum, boolean centered) {
        super(parameters, lr, defaults(alpha, eps, weightDecay, momentum, centered));
    }

    private static Map<String, Object> defaults(double alpha, double eps, double weightDecay, double momentum,
                                                boolean centered) {
        if (!(alpha >= 0) || !(eps >= 0) || !(weightDecay >= 0) || !(momentum >= 0)) {
            throw new IllegalArgumentException("alpha, eps, weight decay and momentum cannot be negative: " + alpha
                                               + ", " + eps + ", " + weightDecay + ", " + momentum);
        }
        Map<String, Object> defaults = new LinkedHashMap<>();
        defaults.put(ALPHA, alpha);
        defaults.put(EPS, eps);
        defaults.put(WEIGHT_DECAY, weightDecay);
        defaults.put(MOMENTUM, momentum);
        defaults.put(CENTERED, centered);
        return defaults;
    }

    @Override
    public void step() {
        eachWithGradient((group, w, g, state) -> {
            double rate = group.lr();
            double alpha = group.get(ALPHA);
            double eps = group.get(EPS);
            double weightDecay = group.get(WEIGHT_DECAY);
            double momentum = group.get(MOMENTUM);
            count(state);
            float[] squares = buffer(state, "square_avg", w.length);
            float[] velocity = momentum > 0 ? buffer(state, "momentum_buffer", w.length) : null;
            float[] means = group.flag(CENTERED) ? buffer(state, "grad_avg", w.length) : null;
            for (int i = 0; i < w.length; i++) {
                double slope = weightDecay != 0.0 ? g[i] + weightDecay * w[i] : g[i];
                squares[i] = (float) (alpha * squares[i] + (1.0 - alpha) * slope * slope);
                double spread = squares[i];
                if (means != null) {
                    means[i] = (float) (means[i] + (1.0 - alpha) * (slope - means[i]));
                    spread -= (double) means[i] * means[i];
                }
                double move = slope / (Math.sqrt(spread) + eps);
                if (velocity != null) {
                    velocity[i] = (float) (momentum * velocity[i] + move);
                    move = velocity[i];
                }
                w[i] = (float) (w[i] - rate * move);
            }
        });
    }
}
