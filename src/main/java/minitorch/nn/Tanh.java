package minitorch.nn;

import minitorch.Tensor;

/** The hyperbolic tangent: any number becomes a number between -1 and 1 (PyTorch: {@code torch.nn.Tanh}). A layer, so that it fits in a {@link Sequential}. */
public class Tanh extends Module {
    @Override
    public Tensor forward(Tensor x) {
        return x.tanh();
    }
}
