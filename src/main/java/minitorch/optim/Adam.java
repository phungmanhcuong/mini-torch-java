package minitorch.optim;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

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
 * With amsgrad, the step divides by the biggest v seen so far, so a weight's step never grows again after a run of
 * big gradients; that form runs in a plain loop, not the vector one. The settings of a group, by PyTorch's names
 * (the pair betas is two numbers here): lr, beta1, beta2, eps, weight_decay, amsgrad, maximize.
 */
public class Adam extends Optimizer {
    private static final String BETA1 = "beta1";
    private static final String BETA2 = "beta2";
    private static final String EPS = "eps";
    private static final String WEIGHT_DECAY = "weight_decay";
    private static final String AMSGRAD = "amsgrad";

    protected final double beta1;
    protected final double beta2;
    protected final double eps;
    protected final double weightDecay;

    /** PyTorch's defaults, the learning rate too: 0.001. */
    public Adam(List<Parameter> parameters) {
        this(parameters, 1e-3);
    }

    /** PyTorch's defaults: betas 0.9 and 0.999, eps 1e-8, no weight decay. */
    public Adam(List<Parameter> parameters, double lr) {
        this(parameters, lr, 0.9, 0.999, 1e-8, 0.0);
    }

    public Adam(List<Parameter> parameters, double lr, double beta1, double beta2, double eps, double weightDecay) {
        this(parameters, lr, beta1, beta2, eps, weightDecay, false);
    }

    public Adam(List<Parameter> parameters, double lr, double beta1, double beta2, double eps, double weightDecay,
                boolean amsgrad) {
        super(parameters, lr, defaults(beta1, beta2, eps, weightDecay, amsgrad));
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.eps = eps;
        this.weightDecay = weightDecay;
    }

    private static Map<String, Object> defaults(double beta1, double beta2, double eps, double weightDecay,
                                                boolean amsgrad) {
        if (!(beta1 >= 0 && beta1 < 1 && beta2 >= 0 && beta2 < 1)) {
            throw new IllegalArgumentException("each beta must be from 0 to below 1: " + beta1 + ", " + beta2);
        }
        if (!(eps >= 0) || !(weightDecay >= 0)) {
            throw new IllegalArgumentException("eps and weight decay cannot be negative: " + eps + ", " + weightDecay);
        }
        Map<String, Object> defaults = new LinkedHashMap<>();
        defaults.put(BETA1, beta1);
        defaults.put(BETA2, beta2);
        defaults.put(EPS, eps);
        defaults.put(WEIGHT_DECAY, weightDecay);
        defaults.put(AMSGRAD, amsgrad);
        return defaults;
    }

    /** Whether the decay is applied to the weight itself (AdamW) and not added to the gradient (Adam). */
    protected boolean decoupled() {
        return false;
    }

    @Override
    public void step() {
        eachWithGradient((group, w, g, state) -> {
            // counted per weight: a weight that sat out a step is not corrected as if it had taken it
            AdamLoop loop = loop(group, count(state));
            float[] mean = buffer(state, "exp_avg", w.length);
            float[] meanOfSquares = buffer(state, "exp_avg_sq", w.length);
            if (group.flag(AMSGRAD)) {
                float[] biggest = buffer(state, "max_exp_avg_sq", w.length);
                Threads.parallelFor(w.length, Threads.PIECE,
                                    (start, end) -> loop.withBiggest(w, g, mean, meanOfSquares, biggest, start, end));
            } else {
                // Every weight is updated on its own, so the weights are shared out between the threads.
                Threads.parallelFor(w.length, Threads.PIECE, (start, end) -> loop.run(w, g, mean, meanOfSquares, start, end));
            }
        });
    }

    /** This step's numbers for the loop, in 32-bit floats; the bias corrections are folded into size and eps. */
    private AdamLoop loop(ParamGroup group, long step) {
        double rate = group.lr();
        double b1 = group.get(BETA1);
        double b2 = group.get(BETA2);
        double decayRate = group.get(WEIGHT_DECAY);
        double stepSize = rate / (1.0 - Math.pow(b1, step));
        double vScale = Math.sqrt(1.0 - Math.pow(b2, step));
        boolean decays = decayRate != 0.0;  // skipped at 0, as in PyTorch
        float decay = decays && !decoupled() ? (float) decayRate : 0f;
        float keep = decays && decoupled() ? (float) (1.0 - rate * decayRate) : 1f;  // PyTorch's form, to the letter
        return new AdamLoop(decay, keep, (float) b1, (float) (1.0 - b1), (float) b2, (float) (1.0 - b2),
                            (float) (stepSize * vScale), (float) (group.get(EPS) * vScale));
    }
}
