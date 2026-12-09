package minitorch.optim;

/**
 * Multiplies each group's rate by {@code gamma} when the epoch count reaches one of the {@code milestones}
 * (PyTorch: {@code torch.optim.lr_scheduler.MultiStepLR}): with milestones 30 and 80 and gamma 0.1, a rate of 0.1
 * is 0.01 from epoch 30 and 0.001 from epoch 80. A milestone given twice multiplies twice.
 */
public class MultiStepLR extends LRScheduler {
    private final int[] milestones;
    private final double gamma;

    /** PyTorch's default gamma: 0.1. */
    public MultiStepLR(Optimizer optimizer, int[] milestones) {
        this(optimizer, milestones, 0.1);
    }

    public MultiStepLR(Optimizer optimizer, int[] milestones, double gamma) {
        super(optimizer);
        if (!(gamma >= 0)) {
            throw new IllegalArgumentException("gamma cannot be negative: " + gamma);
        }
        this.milestones = milestones.clone();
        this.gamma = gamma;
        start();
    }

    private int reached(int from, int to) {
        int count = 0;
        for (int milestone : milestones) {
            if (milestone >= from && milestone <= to) {
                count++;
            }
        }
        return count;
    }

    @Override
    protected double[] rates() {
        int times = reached(lastEpoch, lastEpoch);
        return times == 0 ? currentRates() : scaled(Math.pow(gamma, times));
    }

    @Override
    protected double[] ratesAtRestart() {
        return baseScaled(Math.pow(gamma, reached(Integer.MIN_VALUE, 0)));
    }
}
