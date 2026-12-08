package minitorch.nn;

import minitorch.Tensor;

/** 0 for a negative number, the number itself otherwise (PyTorch: {@code torch.nn.ReLU}). A layer, so that it fits in a {@link Sequential}. */
public class ReLU extends Module {
    @Override
    public Tensor forward(Tensor x) {
        return x.relu();
    }
}
