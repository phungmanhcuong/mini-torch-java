package minitorch.nn;

import minitorch.Tensor;

/** x times sigmoid(x), a smooth relative of ReLU (PyTorch: {@code torch.nn.SiLU}). A layer, so that it fits in a {@link Sequential}. */
public class SiLU extends Module {
    @Override
    public Tensor forward(Tensor x) {
        return x.silu();
    }
}
