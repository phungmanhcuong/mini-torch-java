package minitorch.optim;

import java.util.Arrays;
import java.util.Map;

/**
 * Cuts the rates when a measured value, such as the validation loss, has stopped getting better
 * (PyTorch: {@code torch.optim.lr_scheduler.ReduceLROnPlateau}). Call {@link #step(double)} with the value once per
 * epoch:
 *
 * <pre>
 * ReduceLROnPlateau schedule = new ReduceLROnPlateau(optimizer, "min", 0.1, 10);
 * ...
 * schedule.step(validationLoss);
 * </pre>
 *
 * After more than {@code patience} epochs in a row without a new best value, every group's rate is multiplied by
 * {@code factor} (but not below {@code minLr}); then {@code cooldown} epochs pass before bad epochs count again.
 * A value counts as better when it beats the best by more than the threshold: in mode "rel" by that share of the
 * best, in mode "abs" by that amount. A cut smaller than {@code eps} is not made.
 */
public class ReduceLROnPlateau extends LRScheduler {
    private final boolean smallerIsBetter;
    private final double factor;
    private final int patience;
    private final double threshold;
    private final boolean relative;
    private final int cooldown;
    private final double[] minLrs;
    private final double eps;
    private double best;
    private int badEpochs;
    private int cooldownLeft;

    /** PyTorch's defaults: smaller is better, a tenth of the rate after more than 10 bad epochs. */
    public ReduceLROnPlateau(Optimizer optimizer) {
        this(optimizer, "min", 0.1, 10);
    }

    /** PyTorch's other defaults: threshold 0.0001 of the best, no cooldown, no lowest rate, eps 1e-8. */
    public ReduceLROnPlateau(Optimizer optimizer, String mode, double factor, int patience) {
        this(optimizer, mode, factor, patience, 1e-4, "rel", 0, 0.0, 1e-8);
    }

    /**
     * Every setting, in PyTorch's order.
     *
     * @param mode          "min" when a smaller value is better (a loss), "max" when a bigger one is (an accuracy)
     * @param thresholdMode "rel" or "abs"
     */
    public ReduceLROnPlateau(Optimizer optimizer, String mode, double factor, int patience, double threshold,
                             String thresholdMode, int cooldown, double minLr, double eps) {
        super(optimizer);
        if (!(factor < 1.0)) {
            throw new IllegalArgumentException("the factor must be below 1: " + factor);
        }
        if (!mode.equals("min") && !mode.equals("max")) {
            throw new IllegalArgumentException("the mode must be \"min\" or \"max\", got " + mode);
        }
        if (!thresholdMode.equals("rel") && !thresholdMode.equals("abs")) {
            throw new IllegalArgumentException("the threshold mode must be \"rel\" or \"abs\", got " + thresholdMode);
        }
        this.smallerIsBetter = mode.equals("min");
        this.factor = factor;
        this.patience = patience;
        this.threshold = threshold;
        this.relative = thresholdMode.equals("rel");
        this.cooldown = cooldown;
        this.minLrs = new double[baseLrs.length];
        Arrays.fill(minLrs, minLr);
        this.eps = eps;
        this.best = smallerIsBetter ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
        this.lastEpoch = 0;
    }

    /** This schedule needs the measured value: call {@link #step(double)}. */
    @Override
    public void step() {
        throw new UnsupportedOperationException("ReduceLROnPlateau needs the measured value: step(value)");
    }

    /** One epoch has passed, and this is the value it gave. */
    public void step(double value) {
        lastEpoch++;
        if (isBetter(value)) {
            best = value;
            badEpochs = 0;
        } else {
            badEpochs++;
        }
        if (cooldownLeft > 0) {
            cooldownLeft--;
            badEpochs = 0;  // bad epochs during the cooldown do not count
        }
        if (badEpochs > patience) {
            double[] rates = currentRates();
            for (int g = 0; g < rates.length; g++) {
                double cut = Math.max(rates[g] * factor, minLrs[g]);
                if (rates[g] - cut > eps) {
                    rates[g] = cut;
                }
            }
            apply(rates);
            cooldownLeft = cooldown;
            badEpochs = 0;
        }
        remember();
    }

    private boolean isBetter(double value) {
        if (smallerIsBetter) {
            return value < (relative ? best * (1.0 - threshold) : best - threshold);
        }
        return value > (relative ? best * (threshold + 1.0) : best + threshold);
    }

    /** The best value so far (PyTorch: {@code best}). */
    public double best() {
        return best;
    }

    @Override
    protected double[] rates() {
        return currentRates();
    }

    @Override
    protected void save(Map<String, Object> state) {
        state.put("best", best);
        state.put("num_bad_epochs", (long) badEpochs);
        state.put("cooldown_counter", (long) cooldownLeft);
    }

    @Override
    protected void load(Map<String, ?> saved) {
        best = ((Number) saved.get("best")).doubleValue();
        badEpochs = ((Number) saved.get("num_bad_epochs")).intValue();
        cooldownLeft = ((Number) saved.get("cooldown_counter")).intValue();
    }
}
