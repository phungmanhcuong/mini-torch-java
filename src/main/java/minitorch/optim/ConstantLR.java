package minitorch.optim;

/**
 * Holds each group's rate at {@code factor} times its value for the first {@code totalIters} epochs, then lets it
 * back up (PyTorch: {@code torch.optim.lr_scheduler.ConstantLR}). Used as a flat warm-up.
 */
public class ConstantLR extends LRScheduler {
    private final double factor;
    private final int totalIters;

    /** PyTorch's defaults: a third of the rate for 5 epochs. */
    public ConstantLR(Optimizer optimizer) {
        this(optimizer, 1.0 / 3, 5);
    }

    public ConstantLR(Optimizer optimizer, double factor, int totalIters) {
        super(optimizer);
        if (!(factor > 0 && factor <= 1)) {
            throw new IllegalArgumentException("the factor must be above 0 and at most 1: " + factor);
        }
        this.factor = factor;
        this.totalIters = totalIters;
        start();
    }

    @Override
    protected double[] rates() {
        if (lastEpoch == 0) {
            return scaled(factor);
        }
        return lastEpoch != totalIters ? currentRates() : scaled(1.0 / factor);
    }

    @Override
    protected double[] ratesAtRestart() {
        return baseScaled(totalIters > 0 ? factor : 1.0);
    }
}
