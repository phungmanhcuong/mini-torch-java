package minitorch.nn;

import minitorch.Tensor;

/**
 * In training mode, sets each number to 0 with chance p and scales the rest by 1 / (1 - p), so the expected total
 * stays the same; in test mode, changes nothing (PyTorch: {@code torch.nn.Dropout}). It stops a model from leaning
 * on any single number.
 */
public class Dropout extends Module {
    private final double p;

    public Dropout() {
        this(0.5);
    }

    public Dropout(double p) {
        if (!(p >= 0.0 && p <= 1.0)) {
            throw new IllegalArgumentException("the dropout chance must be between 0 and 1, got " + p);
        }
        this.p = p;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.dropout(x, p, isTraining());
    }
}
