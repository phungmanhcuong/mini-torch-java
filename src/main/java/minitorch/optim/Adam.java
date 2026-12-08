package minitorch.optim;

import java.util.List;

import minitorch.Threads;
import minitorch.nn.Parameter;

/**
 * Adam: every weight gets a step of about the learning rate, whatever the size of its gradient
 * (PyTorch: {@code torch.optim.Adam}). For each weight it keeps two running averages:
 *
 * <pre>
 * m = beta1 * m + (1 - beta1) * gradient            the usual direction
 * v = beta2 * v + (1 - beta2) * gradient * gradient  the usual size, squared
 * weight = weight - lr * mHat / (sqrt(vHat) + eps)
 * </pre>
 *
 * mHat and vHat are m and v divided by (1 - beta^steps): both averages start at 0, so they are too small at first,
 * and this division makes up for it. Dividing the direction by the size is what makes the step about lr: a weight
 * with a steady gradient moves by lr, one whose gradient flips sign moves much less. When every gradient of a weight
 * is much smaller than eps, eps takes over and the step is only about lr * gradient / eps.
 *
 * <p>With weight decay, weightDecay * weight is added to the gradient first ({@link AdamW} does this differently).
 * Not supported: amsgrad.
 */
public class Adam extends Optimizer {
    protected final double beta1;
    protected final double beta2;
    protected final double eps;
    protected final double weightDecay;
    private final float[][] m;
    private final float[][] v;
    private final int[] steps;

    /** PyTorch's defaults, the learning rate too: 0.001. */
    public Adam(List<Parameter> parameters) {
        this(parameters, 1e-3);
    }

    /** PyTorch's defaults: betas 0.9 and 0.999, eps 1e-8, no weight decay. */
    public Adam(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.9, 0.999, 1e-8, 0.0);
    }

    public Adam(List<Parameter> parameters, double lr, double beta1, double beta2, double eps, double weightDecay) {
        super(parameters, lr);
        if (!(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1)) {
            throw new IllegalArgumentException("each beta must be from 0 to below 1: " + beta1 + ", " + beta2);
        }
        if (!(eps >= 0) || !(weightDecay >= 0)) {
            throw new IllegalArgumentException("eps and weight decay cannot be negative: " + eps + ", " + weightDecay);
        }
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.eps = eps;
        this.weightDecay = weightDecay;
        this.m = new float[this.parameters.size()][];
        this.v = new float[this.parameters.size()][];
        this.steps = new int[this.parameters.size()];
    }

    /** Whether the decay is applied to the weight itself (AdamW) and not added to the gradient (Adam). */
    protected boolean decoupled() {
        return false;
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
            if (m[p] == null) {
                m[p] = new float[w.length];
                v[p] = new float[w.length];
            }
            steps[p]++;  // counted per weight: a weight that sat out a step is not corrected as if it had taken it
            double stepSize = lr / (1.0 - Math.pow(beta1, steps[p]));
            double vScale = Math.sqrt(1.0 - Math.pow(beta2, steps[p]));
            float[] mean = m[p];
            float[] meanOfSquares = v[p];
            // Every weight is updated on its own, so the weights are shared out between the threads.
            Threads.parallelFor(w.length, Threads.PIECE, (start, end) -> {
                for (int i = start; i < end; i++) {
                    double weight = w[i];
                    double slope = g[i];
                    if (weightDecay != 0.0) {  // skipped at 0, as in PyTorch
                        if (decoupled()) {
                            weight *= 1.0 - lr * weightDecay;  // PyTorch's form, to the letter
                        } else {
                            slope += weightDecay * weight;
                        }
                    }
                    mean[i] = (float) (beta1 * mean[i] + (1.0 - beta1) * slope);
                    meanOfSquares[i] = (float) (beta2 * meanOfSquares[i] + (1.0 - beta2) * slope * slope);
                    w[i] = (float) (weight - stepSize * mean[i] / (Math.sqrt(meanOfSquares[i]) / vScale + eps));
                }
            });
        }
    }
}
