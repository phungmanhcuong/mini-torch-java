package minitorch;

import java.util.List;
import java.util.function.UnaryOperator;

/**
 * Tensor hooks (PyTorch: {@code x.register_hook(fn)}): during backward(), each hook of a tensor sees the gradient
 * that reached it, as a tensor of its shape and kind, and may hand back another one of the same shape to use instead
 * (null keeps it). A leaf's hooks run before its .grad is added to.
 */
final class Hooks {
    private Hooks() {
    }

    /** The gradient array after every hook: float[] stays float[], double[] stays double[]. */
    static Object apply(List<UnaryOperator<Tensor>> hooks, Object grad, Shape shape, DType dtype) {
        Object current = grad;
        for (UnaryOperator<Tensor> hook : List.copyOf(hooks)) {  // a hook may remove itself
            Tensor seen = current instanceof float[] narrow ? new Tensor(narrow.clone(), shape)
                : Tensor.ofWide(((double[]) current).clone(), dtype, shape);
            Tensor replaced = hook.apply(seen);
            if (replaced != null) {
                if (!replaced.shape().equals(shape)) {
                    throw new IllegalStateException("a hook gave a gradient of shape " + replaced.shape()
                                                    + " for a tensor of shape " + shape);
                }
                current = current instanceof float[] ? replaced.toFloatArray() : replaced.toDoubleArray();
            }
        }
        return current;
    }
}
