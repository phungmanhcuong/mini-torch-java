package minitorch.nn;

import minitorch.Tensor;

/**
 * Every axis after the first as one: (batch, 16, 2, 2) becomes (batch, 64), ready for a Linear layer
 * (PyTorch: {@code torch.nn.Flatten()}). With a first and a last axis, only those axes are joined.
 */
public class Flatten extends Module {
    private final int startDim;
    private final int endDim;

    /** From axis 1 to the last, as in PyTorch. */
    public Flatten() {
        this(1, -1);
    }

    /** The axes from {@code startDim} to {@code endDim} become one; -1 is the last axis. */
    public Flatten(int startDim, int endDim) {
        this.startDim = startDim;
        this.endDim = endDim;
    }

    @Override
    public Tensor forward(Tensor x) {
        if (endDim == -1 || x.dim() == 0 || x.shape().axis(endDim) == x.dim() - 1) {
            return x.flatten(startDim);
        }
        int start = x.shape().axis(startDim);
        int end = x.shape().axis(endDim);
        if (start > end) {
            throw new IllegalArgumentException("Flatten from axis " + startDim + " to axis " + endDim + " of "
                                               + x.shape() + ": the first axis comes after the last");
        }
        int[] sizes = x.shape().sizes();
        int[] joined = new int[sizes.length - (end - start)];
        for (int axis = 0, to = 0; axis < sizes.length; axis++) {
            if (axis > start && axis <= end) {
                joined[start] *= sizes[axis];
            } else {
                joined[to++] = sizes[axis];
            }
        }
        return x.reshape(joined);
    }
}
