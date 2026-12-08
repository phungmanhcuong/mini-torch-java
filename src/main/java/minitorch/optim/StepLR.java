package minitorch.optim;

/**
 * Changes the learning rate as training goes on: every {@code stepSize}-th call of {@link #step()} multiplies the
 * optimizer's current rate by {@code gamma} (PyTorch: {@code torch.optim.lr_scheduler.StepLR}). With a gamma below
 * 1, such as 0.1, the rate gets smaller. Call step() once per epoch, after the optimizer's steps.
 */
public class StepLR {
    private final Optimizer optimizer;
    private final int stepSize;
    private final double gamma;
    private int epochs;

    /** PyTorch's default gamma: 0.1. */
    public StepLR(Optimizer optimizer, int stepSize) {
        this(optimizer, stepSize, 0.1);
    }

    public StepLR(Optimizer optimizer, int stepSize, double gamma) {
        if (optimizer == null || stepSize < 1 || !(gamma >= 0)) {
            throw new IllegalArgumentException("StepLR needs an optimizer, a stepSize of at least 1 and a gamma that "
                                               + "is not negative; got " + optimizer + ", " + stepSize + ", " + gamma);
        }
        this.optimizer = optimizer;
        this.stepSize = stepSize;
        this.gamma = gamma;
    }

    public void step() {
        epochs++;
        if (epochs % stepSize == 0) {
            optimizer.setLr(optimizer.lr() * gamma);  // the current rate, so a rate set by hand is kept
        }
    }
}
