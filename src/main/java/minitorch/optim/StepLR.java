package minitorch.optim;

/**
 * Every {@code stepSize}-th call of {@link #step()} multiplies each group's current rate by {@code gamma}
 * (PyTorch: {@code torch.optim.lr_scheduler.StepLR}). With a gamma below 1, such as 0.1, the rate gets smaller.
 * Call step() once per epoch, after the optimizer's steps.
 */
public class StepLR extends LRScheduler {
    private final int stepSize;
    private final double gamma;

    /** PyTorch's default gamma: 0.1. */
    public StepLR(Optimizer optimizer, int stepSize) {
        this(optimizer, stepSize, 0.1);
    }

    public StepLR(Optimizer optimizer, int stepSize, double gamma) {
        super(optimizer);
        if (stepSize < 1 || !(gamma >= 0)) {
            throw new IllegalArgumentException("StepLR needs a stepSize of at least 1 and a gamma that is not "
                                               + "negative; got " + stepSize + ", " + gamma);
        }
        this.stepSize = stepSize;
        this.gamma = gamma;
        start();
    }

    @Override
    protected double[] rates() {
        // the current rate, so a rate set by hand is kept
        return lastEpoch == 0 || lastEpoch % stepSize != 0 ? currentRates() : scaled(gamma);
    }

    @Override
    protected double[] ratesAtRestart() {
        return baseLrs.clone();
    }
}
