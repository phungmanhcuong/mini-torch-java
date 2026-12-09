package minitorch.optim;

/**
 * Lets each group's rate fall to 0 in {@code totalIters} epochs along (1 - epoch / totalIters) to the
 * {@code power}: a straight line for power 1 (PyTorch: {@code torch.optim.lr_scheduler.PolynomialLR}).
 */
public class PolynomialLR extends LRScheduler {
    private final int totalIters;
    private final double power;

    /** PyTorch's defaults: a straight line to 0 in 5 epochs. */
    public PolynomialLR(Optimizer optimizer) {
        this(optimizer, 5, 1.0);
    }

    public PolynomialLR(Optimizer optimizer, int totalIters, double power) {
        super(optimizer);
        if (totalIters < 1) {
            throw new IllegalArgumentException("the number of epochs must be at least 1: " + totalIters);
        }
        this.totalIters = totalIters;
        this.power = power;
        start();
    }

    @Override
    protected double[] rates() {
        if (isInitial() || lastEpoch > totalIters) {
            return currentRates();
        }
        return scaled(Math.pow((1.0 - (double) lastEpoch / totalIters) / (1.0 - (double) (lastEpoch - 1) / totalIters),
                               power));
    }

    @Override
    protected double[] ratesAtRestart() {
        return baseLrs.clone();
    }
}
