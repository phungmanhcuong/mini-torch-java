package minitorch.nn;

import minitorch.Tensor;

/**
 * Gives back its input as it is (PyTorch: {@code torch.nn.Identity}). It stands in for a layer that is switched
 * off, so the model around it keeps its shape.
 */
public class Identity extends Module {
    @Override
    public Tensor forward(Tensor x) {
        return x;
    }
}
