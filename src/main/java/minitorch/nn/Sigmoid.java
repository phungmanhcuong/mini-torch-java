package minitorch.nn;

import minitorch.Tensor;

/** 1 / (1 + e^-x): any number becomes a number between 0 and 1 (PyTorch: {@code torch.nn.Sigmoid}). A layer, so that it fits in a {@link Sequential}. */
public class Sigmoid extends Module {
    @Override
    public Tensor forward(Tensor x) {
        return x.sigmoid();
    }
}
