package minitorch.optim;

import java.util.function.IntToDoubleFunction;

/**
 * At every epoch, multiplies each group's current rate by what a function gives for the epoch number
 * (PyTorch: {@code torch.optim.lr_scheduler.MultiplicativeLR}). {@link LambdaLR} multiplies the starting rate;
 * this one the rate as it is now.
 */
public class MultiplicativeLR extends LRScheduler {
    private final IntToDoubleFunction factor;

    public MultiplicativeLR(Optimizer optimizer, IntToDoubleFunction factor) {
        super(optimizer);
        if (factor == null) {
            throw new IllegalArgumentException("a function is needed");
        }
        this.factor = factor;
        start();
    }

    @Override
    protected double[] rates() {
        return isInitial() ? currentRates() : scaled(factor.applyAsDouble(lastEpoch));
    }
}
