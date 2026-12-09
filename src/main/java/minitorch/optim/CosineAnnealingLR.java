package minitorch.optim;

/**
 * Lets each group's rate fall along half a cosine wave from its starting value to {@code etaMin} in {@code tMax}
 * epochs: slowly at first, fastest in the middle, slowly at the end
 * (PyTorch: {@code torch.optim.lr_scheduler.CosineAnnealingLR}):
 *
 * <pre>
 * rate = etaMin + (start - etaMin) * (1 + cos(pi * epoch / tMax)) / 2
 * </pre>
 *
 * Stepped past tMax, the rate climbs back up the other half of the wave, as in PyTorch. Like PyTorch, each step
 * works from the rate as it is now, so the numbers above hold when nothing else changes the rate.
 */
public class CosineAnnealingLR extends LRScheduler {
    private final int tMax;
    private final double etaMin;

    /** Down to 0, PyTorch's default. */
    public CosineAnnealingLR(Optimizer optimizer, int tMax) {
        this(optimizer, tMax, 0.0);
    }

    public CosineAnnealingLR(Optimizer optimizer, int tMax, double etaMin) {
        super(optimizer);
        if (tMax < 1) {
            throw new IllegalArgumentException("the number of epochs must be at least 1: " + tMax);
        }
        this.tMax = tMax;
        this.etaMin = etaMin;
        start();
    }

    @Override
    protected double[] rates() {
        double[] rates = currentRates();
        if (isInitial()) {
            return rates;
        }
        boolean turning = (lastEpoch - 1 - tMax) % (2 * tMax) == 0;  // the lowest point: start back up
        for (int g = 0; g < rates.length; g++) {
            rates[g] = turning
                ? rates[g] + (baseLrs[g] - etaMin) * (1 - Math.cos(Math.PI / tMax)) / 2
                : (1 + Math.cos(Math.PI * lastEpoch / tMax)) / (1 + Math.cos(Math.PI * (lastEpoch - 1) / tMax))
                  * (rates[g] - etaMin) + etaMin;
        }
        return rates;
    }

    @Override
    protected double[] ratesAtRestart() {
        double[] rates = baseLrs.clone();
        for (int g = 0; g < rates.length; g++) {
            rates[g] = etaMin + (rates[g] - etaMin) * (1 + Math.cos(0.0)) / 2;
        }
        return rates;
    }
}
