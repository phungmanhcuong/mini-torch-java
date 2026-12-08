package minitorch.nn;

import minitorch.Tensor;

/**
 * Every axis after the first as one: (batch, 16, 2, 2) becomes (batch, 64), ready for a Linear layer
 * (PyTorch: {@code torch.nn.Flatten()}).
 */
public class Flatten extends Module {
    @Override
    public Tensor forward(Tensor x) {
        return x.flatten(1);
    }
}
