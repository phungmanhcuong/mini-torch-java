package minitorch.optim;

import java.util.List;

import minitorch.nn.Parameter;

/**
 * What changes the weights after {@code loss.backward()} has found their gradients
 * (PyTorch: {@code torch.optim.Optimizer}). One training step is always the same three lines:
 *
 * <pre>
 * optimizer.zeroGrad();   // forget the last step's gradients
 * loss.backward();        // find this step's gradients
 * optimizer.step();       // move every weight a little, against its gradient
 * </pre>
 *
 * A weight without a gradient (it took no part in the loss) is left alone by {@code step()}, as in PyTorch. A weight
 * that is in the list twice is moved twice per step; PyTorch warns about such a list, so give each weight once
 * ({@code model.parameters()} does).
 */
public abstract class Optimizer {
    protected final List<Parameter> parameters;
    protected double lr;

    protected Optimizer(List<Parameter> parameters, double lr) {
        if (parameters.isEmpty()) {
            throw new IllegalArgumentException("an optimizer needs at least one weight");
        }
        if (!(lr >= 0)) {
            throw new IllegalArgumentException("the learning rate cannot be negative: " + lr);
        }
        this.parameters = List.copyOf(parameters);
        this.lr = lr;
    }

    /** Moves every weight once, using its gradient. */
    public abstract void step();

    /** Forgets every weight's gradient; without it, the next backward() would add to the old gradients. */
    public void zeroGrad() {
        for (Parameter parameter : parameters) {
            parameter.zeroGrad();
        }
    }

    /** The learning rate: how big a step is. */
    public double lr() {
        return lr;
    }

    public void setLr(double lr) {
        if (!(lr >= 0)) {
            throw new IllegalArgumentException("the learning rate cannot be negative: " + lr);
        }
        this.lr = lr;
    }
}
