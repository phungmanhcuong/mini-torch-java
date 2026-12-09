package minitorch;

/**
 * Gradients switched on or off for this thread until {@link #close()}: {@code try (var on = Torch.enableGrad())
 * { ... }} (PyTorch: {@code torch.enable_grad()}, {@code torch.set_grad_enabled(mode)}). Closing puts back what was
 * there before, so the two nest with {@link Torch#noGrad()} as in PyTorch.
 */
public final class GradMode implements AutoCloseable {
    private final boolean before = Tensor.GRADIENTS_ON.get();

    GradMode(boolean on) {
        Tensor.GRADIENTS_ON.set(on);
    }

    /** Whether operations record what they need for backward() in this thread (PyTorch: is_grad_enabled). */
    public static boolean isEnabled() {
        return Tensor.GRADIENTS_ON.get();
    }

    @Override
    public void close() {
        if (before) {
            Tensor.GRADIENTS_ON.remove();  // back to the default (on)
        } else {
            Tensor.GRADIENTS_ON.set(Boolean.FALSE);
        }
    }
}
