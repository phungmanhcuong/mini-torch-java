package minitorch.optim;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.nn.Parameter;

/**
 * Adamax: {@link Adam} that divides by the biggest recent gradient, not by the average squared one
 * (PyTorch: {@code torch.optim.Adamax}):
 *
 * <pre>
 * m = beta1 * m + (1 - beta1) * gradient
 * u = max(beta2 * u, |gradient| + eps)
 * weight = weight - lr / (1 - beta1^steps) * m / u
 * </pre>
 *
 * A group's settings, by PyTorch's names (the pair betas is two numbers here): lr, beta1, beta2, eps, weight_decay,
 * maximize.
 */
public class Adamax extends Optimizer {
    private static final String BETA1 = "beta1";
    private static final String BETA2 = "beta2";
    private static final String EPS = "eps";
    private static final String WEIGHT_DECAY = "weight_decay";

    /** PyTorch's defaults, the learning rate too: 0.002. */
    public Adamax(List<Parameter> parameters) {
        this(parameters, 2e-3);
    }

    /** PyTorch's defaults: betas 0.9 and 0.999, eps 1e-8, no weight decay. */
    public Adamax(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.9, 0.999, 1e-8, 0.0);
    }

    public Adamax(List<Parameter> parameters, double lr, double beta1, double beta2, double eps, double weightDecay) {
        super(parameters, lr, Betas.defaults(beta1, beta2, eps, weightDecay));
    }

    @Override
    public void step() {
        eachWithGradient((group, w, g, state) -> {
            double beta1 = group.get(BETA1);
            double beta2 = group.get(BETA2);
            double eps = group.get(EPS);
            double weightDecay = group.get(WEIGHT_DECAY);
            double rate = group.lr() / (1.0 - Math.pow(beta1, count(state)));
            float[] mean = buffer(state, "exp_avg", w.length);
            float[] biggest = buffer(state, "exp_inf", w.length);
            for (int i = 0; i < w.length; i++) {
                double slope = weightDecay != 0.0 ? g[i] + weightDecay * w[i] : g[i];
                mean[i] = (float) (mean[i] + (1.0 - beta1) * (slope - mean[i]));
                biggest[i] = (float) Math.max(beta2 * biggest[i], Math.abs(slope) + eps);
                w[i] = (float) (w[i] - rate * mean[i] / biggest[i]);
            }
        });
    }

    /** The settings that the Adam family shares, checked: used by {@link Adamax}, {@link NAdam}, {@link RAdam}. */
    static final class Betas {
        private Betas() {
        }

        static Map<String, Object> defaults(double beta1, double beta2, double eps, double weightDecay) {
            if (!(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1)) {
                throw new IllegalArgumentException("each beta must be from 0 to below 1: " + beta1 + ", " + beta2);
            }
            if (!(eps >= 0) || !(weightDecay >= 0)) {
                throw new IllegalArgumentException("eps and weight decay cannot be negative: " + eps + ", "
                                                   + weightDecay);
            }
            Map<String, Object> defaults = new LinkedHashMap<>();
            defaults.put(BETA1, beta1);
            defaults.put(BETA2, beta2);
            defaults.put(EPS, eps);
            defaults.put(WEIGHT_DECAY, weightDecay);
            return defaults;
        }
    }
}
