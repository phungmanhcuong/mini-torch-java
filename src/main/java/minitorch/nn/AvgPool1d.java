package minitorch.nn;

import minitorch.Tensor;

/** The mean of each window along (batch, channels, length) (PyTorch: {@code torch.nn.AvgPool1d}). */
public class AvgPool1d extends Module {
    private final int kernelSize;
    private final int stride;
    private final int padding;
    private final boolean ceilMode;
    private final boolean countIncludePad;

    /** Windows side by side: the stride is the kernel size, as in PyTorch. */
    public AvgPool1d(int kernelSize) {
        this(kernelSize, kernelSize, 0, false, true);
    }

    public AvgPool1d(int kernelSize, int stride, int padding, boolean ceilMode, boolean countIncludePad) {
        new Pooling.Settings(new int[] {1, kernelSize}, new int[] {1, stride}, new int[] {0, padding},
                             new int[] {1, 1}, ceilMode);
        this.kernelSize = kernelSize;
        this.stride = stride;
        this.padding = padding;
        this.ceilMode = ceilMode;
        this.countIncludePad = countIncludePad;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.avgPool1d(x, kernelSize, stride, padding, ceilMode, countIncludePad);
    }
}
