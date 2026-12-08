package minitorch.optim;

/**
 * Makes the learning rate smaller as training goes on: times {@code gamma} after every {@code stepSize} calls of
 * {@link #step()} (PyTorch: {@code torch.optim.lr_scheduler.StepLR}). Call step() once per epoch, after the
 * optimizer's steps.
 */
public class StepLR {
    private final Optimizer optimizer;
    private final double startLr;
    private final int stepSize;
    private final double gamma;
    private int epochs;

    public StepLR(Optimizer optimizer, int stepSize, double gamma) {
        if (stepSize < 1) {
            throw new IllegalArgumentException("stepSize must be at least 1");
        }
        this.optimizer = optimizer;
        this.startLr = optimizer.lr();
        this.stepSize = stepSize;
        this.gamma = gamma;
    }

    public void step() {
        epochs++;
        optimizer.setLr(startLr * Math.pow(gamma, epochs / stepSize));  // whole-number division: 0, 0, 0, 1, 1, ...
    }
}
