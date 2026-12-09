package minitorch.optim;

import java.util.List;

import minitorch.nn.Parameter;

/**
 * Adam with weight decay done separately (PyTorch: {@code torch.optim.AdamW}): each step first shrinks the weight,
 * weight = weight * (1 - lr * weightDecay), and then takes the Adam step on the plain gradient. In {@link Adam}
 * the decay is added to the gradient and so gets divided by the gradient's usual size; here it is not.
 */
public class AdamW extends Adam {
    /** PyTorch's defaults, the learning rate too: 0.001. */
    public AdamW(List<Parameter> parameters) {
        this(parameters, 1e-3);
    }

    /** PyTorch's defaults: betas 0.9 and 0.999, eps 1e-8, weight decay 0.01. */
    public AdamW(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.9, 0.999, 1e-8, 0.01);
    }

    public AdamW(List<Parameter> parameters, double lr, double beta1, double beta2, double eps, double weightDecay) {
        super(parameters, lr, beta1, beta2, eps, weightDecay);
    }

    public AdamW(List<Parameter> parameters, double lr, double beta1, double beta2, double eps, double weightDecay,
                 boolean amsgrad) {
        super(parameters, lr, beta1, beta2, eps, weightDecay, amsgrad);
    }

    @Override
    protected boolean decoupled() {
        return true;
    }
}
