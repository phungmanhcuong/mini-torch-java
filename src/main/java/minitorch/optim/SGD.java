package minitorch.optim;

import java.util.List;

import minitorch.nn.Parameter;

/**
 * The simplest rule: weight = weight - lr * gradient (PyTorch: {@code torch.optim.SGD}).
 *
 * <p>With momentum, the step follows a running sum of gradients, velocity = momentum * velocity + gradient, so
 * steps in a steady direction grow and steps that flip sign cancel. With weight decay, weightDecay * weight is added
 * to the gradient first, which pulls every weight toward 0. Not supported: dampening, Nesterov momentum.
 */
public class SGD extends Optimizer {
    private final double momentum;
    private final double weightDecay;
    private final float[][] velocity;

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

    /** Mind the order: PyTorch has dampening between momentum and weight decay; here there is no dampening. */
    public SGD(List<Parameter> parameters, double lr, double momentum, double weightDecay) {
        super(parameters, lr);
        if (!(momentum >= 0) || !(weightDecay >= 0)) {
            throw new IllegalArgumentException("momentum and weight decay cannot be negative: " + momentum + ", "
                                               + weightDecay);
        }
        this.momentum = momentum;
        this.weightDecay = weightDecay;
        this.velocity = new float[this.parameters.size()][];
    }

    @Override
    public void step() {
        for (int p = 0; p < parameters.size(); p++) {
            Parameter parameter = parameters.get(p);
            if (parameter.grad() == null) {
                continue;
            }
            float[] w = parameter.data();
            float[] g = parameter.grad().data();
            boolean first = velocity[p] == null;
            if (momentum != 0.0 && first) {
                velocity[p] = new float[w.length];
            }
            for (int i = 0; i < w.length; i++) {
                // weight decay is skipped at 0, so that an infinite weight times 0 does not make a NaN
                double slope = weightDecay != 0.0 ? g[i] + weightDecay * w[i] : g[i];
                if (momentum != 0.0) {
                    slope = first ? slope : momentum * velocity[p][i] + slope;  // the first velocity is the gradient (with its decay)
                    velocity[p][i] = (float) slope;
                }
                w[i] = (float) (w[i] - lr * slope);
            }
        }
    }
}
