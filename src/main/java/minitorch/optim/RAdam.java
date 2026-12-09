package minitorch.optim;

import java.util.List;
import java.util.Map;

import minitorch.nn.Parameter;

/**
 * RAdam: {@link Adam} that does not trust its "usual size" v during the first steps, when v has seen too few
 * gradients (PyTorch: {@code torch.optim.RAdam}). It works out how many gradients v stands for, rho; while rho is
 * 5 or less, the step is plain momentum, lr * mHat; after that it is Adam's step times a factor that grows to 1:
 *
 * <pre>
 * rhoMax = 2 / (1 - beta2) - 1
 * rho    = rhoMax - 2 * steps * beta2^steps / (1 - beta2^steps)
 * factor = sqrt((rho - 4) * (rho - 2) * rhoMax / ((rhoMax - 4) * (rhoMax - 2) * rho))
 * weight = weight - lr * mHat * factor * sqrt(1 - beta2^steps) / (sqrt(v) + eps)      when rho is above 5
 * </pre>
 *
 * A group's settings, by PyTorch's names (the pair betas is two numbers here): lr, beta1, beta2, eps, weight_decay,
 * decoupled_weight_decay (the decay shrinks the weight itself, as in {@link AdamW}), maximize.
 */
public class RAdam extends Optimizer {
    private static final String DECOUPLED = "decoupled_weight_decay";

    /** PyTorch's defaults, the learning rate too: 0.001. */
    public RAdam(List<Parameter> parameters) {
        this(parameters, 1e-3);
    }

    /** PyTorch's defaults: betas 0.9 and 0.999, eps 1e-8, no weight decay. */
    public RAdam(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.9, 0.999, 1e-8, 0.0, false);
    }

    /** Every setting, in PyTorch's order. */
    public RAdam(List<Parameter> parameters, double lr, double beta1, double beta2, double eps, double weightDecay,
                 boolean decoupledWeightDecay) {
        super(parameters, lr, defaults(beta1, beta2, eps, weightDecay, decoupledWeightDecay));
    }

    private static Map<String, Object> defaults(double beta1, double beta2, double eps, double weightDecay,
                                                boolean decoupled) {
        Map<String, Object> defaults = Adamax.Betas.defaults(beta1, beta2, eps, weightDecay);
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
            long step = count(state);
            double correction1 = 1.0 - Math.pow(beta1, step);
            double correction2 = 1.0 - Math.pow(beta2, step);
            double rhoMax = 2.0 / (1.0 - beta2) - 1.0;
            double rho = rhoMax - 2.0 * step * Math.pow(beta2, step) / correction2;
            boolean trusted = rho > 5.0;
            double factor = trusted ? Math.sqrt((rho - 4) * (rho - 2) * rhoMax / ((rhoMax - 4) * (rhoMax - 2) * rho))
                                      * Math.sqrt(correction2) : 1.0;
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
                double move = mean[i] / correction1 * factor;
                w[i] = (float) (weight - rate * (trusted ? move / (Math.sqrt(squares[i]) + eps) : move));
            }
        });
    }
}
