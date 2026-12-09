package minitorch.optim;

import java.util.List;
import java.util.Map;

import minitorch.nn.Parameter;

/**
 * NAdam: {@link Adam} with Nesterov momentum, which uses the average gradient as it will be after this step
 * (PyTorch: {@code torch.optim.NAdam}). The share of the momentum, mu, grows slowly with the step count:
 *
 * <pre>
 * mu     = beta1 * (1 - 0.5 * 0.96^(steps * momentumDecay)),  muNext the same for steps + 1
 * m = beta1 * m + (1 - beta1) * gradient,   v = beta2 * v + (1 - beta2) * gradient * gradient
 * size   = sqrt(v / (1 - beta2^steps)) + eps
 * weight = weight - lr * (1 - mu) / (1 - product of all mu so far) * gradient / size
 *                 - lr * muNext / (1 - that product * muNext) * m / size
 * </pre>
 *
 * A group's settings, by PyTorch's names (the pair betas is two numbers here): lr, beta1, beta2, eps, weight_decay,
 * momentum_decay, decoupled_weight_decay (the decay shrinks the weight itself, as in {@link AdamW}), maximize.
 */
public class NAdam extends Optimizer {
    private static final String MOMENTUM_DECAY = "momentum_decay";
    private static final String DECOUPLED = "decoupled_weight_decay";
    private static final String MU_PRODUCT = "mu_product";

    /** PyTorch's defaults, the learning rate too: 0.002. */
    public NAdam(List<Parameter> parameters) {
        this(parameters, 2e-3);
    }

    /** PyTorch's defaults: betas 0.9 and 0.999, eps 1e-8, no weight decay, momentum decay 0.004. */
    public NAdam(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.9, 0.999, 1e-8, 0.0, 4e-3, false);
    }

    /** Every setting, in PyTorch's order. */
    public NAdam(List<Parameter> parameters, double lr, double beta1, double beta2, double eps, double weightDecay,
                 double momentumDecay, boolean decoupledWeightDecay) {
        super(parameters, lr, defaults(beta1, beta2, eps, weightDecay, momentumDecay, decoupledWeightDecay));
    }

    private static Map<String, Object> defaults(double beta1, double beta2, double eps, double weightDecay,
                                                double momentumDecay, boolean decoupled) {
        if (!(momentumDecay >= 0)) {
            throw new IllegalArgumentException("the momentum decay cannot be negative: " + momentumDecay);
        }
        Map<String, Object> defaults = Adamax.Betas.defaults(beta1, beta2, eps, weightDecay);
        defaults.put(MOMENTUM_DECAY, momentumDecay);
        defaults.put(DECOUPLED, decoupled);
        return defaults;
    }

    @Override
    public void step() {
        eachWithGradient((group, w, g, state) -> {
            double rate = group.lr();
            double beta1 = group.get("beta1");
            double beta2 = group.get("beta2");
            double eps = group.get("eps");
            double weightDecay = group.get("weight_decay");
            double momentumDecay = group.get(MOMENTUM_DECAY);
            long step = count(state);
            double correction = 1.0 - Math.pow(beta2, step);
            double mu = beta1 * (1.0 - 0.5 * Math.pow(0.96, step * momentumDecay));
            double muNext = beta1 * (1.0 - 0.5 * Math.pow(0.96, (step + 1) * momentumDecay));
            // PyTorch keeps this product as a 32-bit number
            float product = (float) (((Number) state.getOrDefault(MU_PRODUCT, 1f)).floatValue() * mu);
            state.put(MU_PRODUCT, product);
            double onGradient = rate * (1.0 - mu) / (1.0 - product);
            double onMean = rate * muNext / (1.0 - product * muNext);
            boolean decoupled = group.flag(DECOUPLED);
            double keep = weightDecay != 0.0 && decoupled ? 1.0 - rate * weightDecay : 1.0;
            double added = decoupled ? 0.0 : weightDecay;
            float[] mean = buffer(state, "exp_avg", w.length);
            float[] squares = buffer(state, "exp_avg_sq", w.length);
            for (int i = 0; i < w.length; i++) {
                double weight = keep == 1.0 ? w[i] : w[i] * keep;
                double slope = added != 0.0 ? g[i] + added * w[i] : g[i];
                mean[i] = (float) (mean[i] + (1.0 - beta1) * (slope - mean[i]));
                squares[i] = (float) (beta2 * squares[i] + (1.0 - beta2) * slope * slope);
                double size = Math.sqrt(squares[i] / correction) + eps;
                w[i] = (float) (weight - onGradient * slope / size - onMean * mean[i] / size);
            }
        });
    }
}
