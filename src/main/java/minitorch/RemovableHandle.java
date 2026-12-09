package minitorch;

/** What {@link Tensor#registerHook} gives back: {@code remove()} takes the hook off again (PyTorch: the same). */
public interface RemovableHandle {
    void remove();
}
