package minitorch;

import java.util.function.UnaryOperator;

/**
 * Operations that change a tensor's own numbers (PyTorch: {@code x.add_(y)}, {@code x.clamp_(0, 1)}, ...). The new
 * numbers are worked out by the ordinary operation and written into the tensor's own array, which tensors sharing
 * it see too. With gradients on, the tensor then stands for the result: its history is that operation, applied to a
 * snapshot of what it was. Its version goes up ({@link Versions}), so a backward step that still needs the old
 * numbers is refused, as in PyTorch.
 */
final class InPlace {
    private InPlace() {
    }

    /** Kinds by what they can hold: true/false, whole numbers, floating-point numbers. */
    private static int category(DType kind) {
        return Math.min(kind.ordinal(), DType.FLOAT32.ordinal());
    }

    static Tensor apply(Tensor x, String name, UnaryOperator<Tensor> op, Tensor... others) {
        boolean on = GradMode.isEnabled();
        if (on && x.requiresGrad() && x.isLeaf()) {
            throw new IllegalStateException(name + ": a leaf tensor that wants a gradient cannot be changed in place, "
                                            + "as in PyTorch; do it inside Torch.noGrad()");
        }
        boolean recording = on && x.requiresGrad();
        for (Tensor other : others) {
            recording |= on && other.requiresGrad();
        }
        Tensor result;
        if (recording) {
            result = op.apply(x.snapshot());
        } else {
            try (Tensor.NoGrad off = Torch.noGrad()) {
                result = op.apply(x);
            }
        }
        if (!result.shape().equals(x.shape())) {
            throw new IllegalArgumentException(name + ": the result has shape " + result.shape() + ", the tensor "
                                               + x.shape() + "; an in-place result keeps the tensor's shape");
        }
        if (category(result.dtype()) > category(x.dtype())) {
            throw new IllegalArgumentException(name + ": a " + result.dtype() + " result cannot be stored in a "
                                               + x.dtype() + " tensor, as in PyTorch");
        }
        if (recording && result.dtype() != x.dtype()) {
            result = result.to(x.dtype());
        }
        x.takeOver(result, recording);
        return x;
    }

    /** Every number {@code value}; the gradient of what was there is 0. */
    static Tensor fill(Tensor x, double value) {
        return apply(x, "fill_", t -> MathOps.where(Torch.zeros(t.shape().sizesForReading(), DType.BOOL), t,
                                                     Torch.scalar(value, t.dtype())));
    }

    /** The numbers of src (broadcast, and turned into this tensor's kind); the gradient goes to src. */
    static Tensor copy(Tensor x, Tensor src) {
        return apply(x, "copy_", t -> MathOps.where(Torch.zeros(t.shape().sizesForReading(), DType.BOOL), t,
                                                     src.to(t.dtype())), src);
    }
}
