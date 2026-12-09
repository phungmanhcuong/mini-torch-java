package minitorch.nn;

import minitorch.Tensor;

/** The mean over a fixed number of parts of each sequence (PyTorch: {@code torch.nn.AdaptiveAvgPool1d}). */
public class AdaptiveAvgPool1d extends Module {
    private final int outputSize;

    public AdaptiveAvgPool1d(int outputSize) {
        if (outputSize < 1) {
            throw new IllegalArgumentException("adaptive pooling needs an output of at least one place");
        }
        this.outputSize = outputSize;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.adaptiveAvgPool1d(x, outputSize);
    }
}
