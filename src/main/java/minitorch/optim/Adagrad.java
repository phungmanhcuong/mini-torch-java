package minitorch.optim;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.nn.Parameter;

/**
 * Adagrad: each weight's step shrinks as its squared gradients add up, so weights that are rarely used keep a big
 * step (PyTorch: {@code torch.optim.Adagrad}):
 *
 * <pre>
 * sum = sum + gradient * gradient
 * weight = weight - lr / (1 + (steps - 1) * lrDecay) * gradient / (sqrt(sum) + eps)
 * </pre>
 *
 * A group's settings, by PyTorch's names: lr, lr_decay, weight_decay, initial_accumulator_value, eps, maximize.
 */
public class Adagrad extends Optimizer {
    private static final String LR_DECAY = "lr_decay";
    private static final String WEIGHT_DECAY = "weight_decay";
    private static final String START = "initial_accumulator_value";
    private static final String EPS = "eps";
    private static final String SUM = "sum";

    /** PyTorch's defaults, the learning rate too: 0.01. */
    public Adagrad(List<Parameter> parameters) {
        this(parameters, 1e-2);
    }

    /** PyTorch's defaults: no decay of the rate, no weight decay, sums that start at 0, eps 1e-10. */
    public Adagrad(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.0, 0.0, 0.0, 1e-10);
    }

    /** Every setting, in PyTorch's order. */
    public Adagrad(List<Parameter> parameters, double lr, double lrDecay, double weightDecay,
                   double initialAccumulatorValue, double eps) {
        super(parameters, lr, defaults(lrDecay, weightDecay, initialAccumulatorValue, eps));
    }

    private static Map<String, Object> defaults(double lrDecay, double weightDecay, double start, double eps) {
        if (!(lrDecay >= 0) || !(weightDecay >= 0) || !(start >= 0) || !(eps >= 0)) {
            throw new IllegalArgumentException("the rate's decay, weight decay, the starting sum and eps cannot be "
                                               + "negative: " + lrDecay + ", " + weightDecay + ", " + start + ", " + eps);
        }
        Map<String, Object> defaults = new LinkedHashMap<>();
        defaults.put(LR_DECAY, lrDecay);
        defaults.put(WEIGHT_DECAY, weightDecay);
        defaults.put(START, start);
        defaults.put(EPS, eps);
        return defaults;
    }

    @Override
    public void step() {
        eachWithGradient((group, w, g, state) -> {
            double weightDecay = group.get(WEIGHT_DECAY);
            double eps = group.get(EPS);
            if (!state.containsKey(SUM)) {
                Arrays.fill(buffer(state, SUM, w.length), (float) group.get(START));
            }
            float[] sum = buffer(state, SUM, w.length);
            double rate = group.lr() / (1.0 + (count(state) - 1) * group.get(LR_DECAY));
            for (int i = 0; i < w.length; i++) {
                double slope = weightDecay != 0.0 ? g[i] + weightDecay * w[i] : g[i];
                sum[i] = (float) (sum[i] + slope * slope);
                w[i] = (float) (w[i] - rate * slope / (Math.sqrt(sum[i]) + eps));
            }
        });
    }
}
