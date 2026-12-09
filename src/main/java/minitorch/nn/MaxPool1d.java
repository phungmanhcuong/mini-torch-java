package minitorch.nn;

import minitorch.Tensor;

/** Keeps the biggest number of each window along (batch, channels, length) (PyTorch: {@code torch.nn.MaxPool1d}). */
public class MaxPool1d extends Module {
    private final int kernelSize;
    private final int stride;
    private final int padding;
    private final int dilation;
    private final boolean ceilMode;

    /** Windows side by side: the stride is the kernel size, as in PyTorch. */
    public MaxPool1d(int kernelSize) {
        this(kernelSize, kernelSize, 0, 1, false);
    }

    public MaxPool1d(int kernelSize, int stride, int padding, int dilation, boolean ceilMode) {
        new Pooling.Settings(new int[] {1, kernelSize}, new int[] {1, stride}, new int[] {0, padding},
                             new int[] {1, dilation}, ceilMode);
        this.kernelSize = kernelSize;
        this.stride = stride;
        this.padding = padding;
        this.dilation = dilation;
        this.ceilMode = ceilMode;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.maxPool1d(x, kernelSize, stride, padding, dilation, ceilMode);
    }
}
