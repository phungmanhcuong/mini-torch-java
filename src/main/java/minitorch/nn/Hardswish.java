package minitorch.nn;

import minitorch.Tensor;

/**
 * A cheap stand-in for silu: 0 below -3, x above 3, x * (x + 3) / 6 between (PyTorch: {@code torch.nn.Hardswish}).
 * A layer, so that it fits in a {@link Sequential}.
 */
public class Hardswish extends Module {
    @Override
    public Tensor forward(Tensor x) {
        return Functional.hardswish(x);
    }
}
