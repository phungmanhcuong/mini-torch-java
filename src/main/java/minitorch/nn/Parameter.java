package minitorch.nn;

import minitorch.Tensor;

/**
 * A tensor that is a weight of a model: it wants a gradient, and an optimizer changes its numbers
 * (PyTorch: {@code torch.nn.Parameter}).
 */
public class Parameter extends Tensor {
    /** A weight with these starting numbers. The tensor's array is used as it is, not copied. */
    public Parameter(Tensor values) {
        super(values.data(), values.shape());
        requiresGrad(true);
    }

    public Parameter(float[] data, int... shape) {
        super(data, shape);
        requiresGrad(true);
    }
}
