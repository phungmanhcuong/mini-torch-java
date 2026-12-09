package minitorch.optim;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.nn.Parameter;

/**
 * The simplest rule: weight = weight - lr * gradient (PyTorch: {@code torch.optim.SGD}).
 *
 * <p>With momentum, the step follows a running sum of gradients,
 * velocity = momentum * velocity + (1 - dampening) * gradient, so steps in a steady direction grow and steps that
 * flip sign cancel. With Nesterov momentum the step is gradient + momentum * velocity: it looks one step ahead.
 * With weight decay, weightDecay * weight is added to the gradient first, which pulls every weight toward 0.
 * The settings of a group, by PyTorch's names: lr, momentum, dampening, weight_decay, nesterov, maximize.
 */
public class SGD extends Optimizer {
    private static final String MOMENTUM = "momentum";
    private static final String DAMPENING = "dampening";
    private static final String WEIGHT_DECAY = "weight_decay";
    private static final String NESTEROV = "nesterov";
    private static final String BUFFER = "momentum_buffer";

    /** PyTorch's default learning rate: 0.001. */
    public SGD(List<Parameter> parameters) {
        this(parameters, 1e-3);
    }

    public SGD(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.0, 0.0);
    }

    public SGD(List<Parameter> parameters, double lr, double momentum) {
        this(parameters, lr, momentum, 0.0);
    }

    /** Mind the order: PyTorch has dampening between momentum and weight decay; this form has no dampening. */
    public SGD(List<Parameter> parameters, double lr, double momentum, double weightDecay) {
        this(parameters, lr, momentum, 0.0, weightDecay, false);
    }

    /** Every setting, in PyTorch's order. Nesterov momentum needs a momentum above 0 and no dampening. */
    public SGD(List<Parameter> parameters, double lr, double momentum, double dampening, double weightDecay,
               boolean nesterov) {
        super(parameters, lr, defaults(momentum, dampening, weightDecay, nesterov));
    }

    private static Map<String, Object> defaults(double momentum, double dampening, double weightDecay,
                                                boolean nesterov) {
        if (!(momentum >= 0) || !(weightDecay >= 0)) {
            throw new IllegalArgumentException("momentum and weight decay cannot be negative: " + momentum + ", "
                                               + weightDecay);
        }
        if (nesterov && (momentum <= 0 || dampening != 0)) {
            throw new IllegalArgumentException("Nesterov momentum needs a momentum above 0 and no dampening; got "
                                               + momentum + " and " + dampening);
        }
        Map<String, Object> defaults = new LinkedHashMap<>();
        defaults.put(MOMENTUM, momentum);
        defaults.put(DAMPENING, dampening);
        defaults.put(WEIGHT_DECAY, weightDecay);
        defaults.put(NESTEROV, nesterov);
        return defaults;
    }

    @Override
    public void step() {
        eachWithGradient((group, w, g, state) -> {
            double rate = group.lr();
            double momentum = group.get(MOMENTUM);
            double fresh = 1.0 - group.get(DAMPENING);
            double weightDecay = group.get(WEIGHT_DECAY);
            boolean nesterov = group.flag(NESTEROV);
            boolean first = momentum != 0.0 && !state.containsKey(BUFFER);
            float[] velocity = momentum != 0.0 ? buffer(state, BUFFER, w.length) : null;
            for (int i = 0; i < w.length; i++) {
                // weight decay is skipped at 0, so that an infinite weight times 0 does not make a NaN
                double slope = weightDecay != 0.0 ? g[i] + weightDecay * w[i] : g[i];
                if (velocity != null) {
                    // the first velocity is the gradient (with its decay), without dampening
                    double kept = first ? slope : momentum * velocity[i] + fresh * slope;
                    velocity[i] = (float) kept;
                    slope = nesterov ? slope + momentum * kept : kept;
                }
                w[i] = (float) (w[i] - rate * slope);
            }
        });
    }
}
