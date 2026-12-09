package minitorch.optim;

/**
 * Moves each group's rate in a straight line from {@code startFactor} times its value to {@code endFactor} times,
 * over {@code totalIters} epochs, and leaves it there (PyTorch: {@code torch.optim.lr_scheduler.LinearLR}). With
 * the defaults it is a warm-up: from a third of the rate up to the full rate in 5 epochs.
 */
public class LinearLR extends LRScheduler {
    private final double startFactor;
    private final double endFactor;
    private final int totalIters;

    /** PyTorch's defaults: from a third of the rate to the full rate in 5 epochs. */
    public LinearLR(Optimizer optimizer) {
        this(optimizer, 1.0 / 3, 1.0, 5);
    }

    public LinearLR(Optimizer optimizer, double startFactor, double endFactor, int totalIters) {
        super(optimizer);
        if (!(startFactor > 0 && startFactor <= 1) || !(endFactor >= 0 && endFactor <= 1) || totalIters < 1) {
            throw new IllegalArgumentException("the start factor must be above 0 and at most 1, the end factor from "
                                               + "0 to 1, the epochs at least 1; got " + startFactor + ", "
                                               + endFactor + ", " + totalIters);
        }
        this.startFactor = startFactor;
        this.endFactor = endFactor;
        this.totalIters = totalIters;
        start();
    }

    @Override
    protected double[] rates() {
        if (lastEpoch == 0) {
            return scaled(startFactor);
        }
        if (lastEpoch > totalIters) {
            return currentRates();
        }
        return scaled(1.0 + (endFactor - startFactor)
                            / (totalIters * startFactor + (lastEpoch - 1) * (endFactor - startFactor)));
    }

    @Override
    protected double[] ratesAtRestart() {
        return baseScaled(startFactor);
    }
}
