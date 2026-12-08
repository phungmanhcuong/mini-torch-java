package minitorch.optim;

import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;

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
 * A weight without a gradient (it took no part in the loss) is left alone by {@code step()}, as in PyTorch. A list
 * that holds the same weight twice is refused (PyTorch only warns, and then moves that weight twice per step):
 * {@code model.parameters()} gives each weight once.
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
        Set<Parameter> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        for (Parameter parameter : parameters) {
            if (!seen.add(parameter)) {
                throw new IllegalArgumentException("the same weight is in the list twice");
            }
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
