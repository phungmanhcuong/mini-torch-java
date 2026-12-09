package minitorch.optim;

/**
 * Multiplies each group's rate by {@code gamma} at every epoch
 * (PyTorch: {@code torch.optim.lr_scheduler.ExponentialLR}).
 */
public class ExponentialLR extends LRScheduler {
    private final double gamma;

    public ExponentialLR(Optimizer optimizer, double gamma) {
        super(optimizer);
        if (!(gamma >= 0)) {
            throw new IllegalArgumentException("gamma cannot be negative: " + gamma);
        }
        this.gamma = gamma;
        start();
    }

    @Override
    protected double[] rates() {
        return isInitial() ? currentRates() : scaled(gamma);
    }

    @Override
    protected double[] ratesAtRestart() {
        return baseLrs.clone();
    }
}
