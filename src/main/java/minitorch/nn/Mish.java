package minitorch.nn;

import minitorch.Tensor;

/**
 * x * tanh(log(1 + e^x)) (PyTorch: {@code torch.nn.Mish}). A layer, so that it fits in a {@link Sequential}.
 */
public class Mish extends Module {
    @Override
    public Tensor forward(Tensor x) {
        return Functional.mish(x);
    }
}
