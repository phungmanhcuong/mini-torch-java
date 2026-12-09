package minitorch.nn;

import minitorch.Tensor;

/**
 * The mean of each small window of an image (PyTorch: {@code torch.nn.AvgPool2d}). With {@code countIncludePad},
 * PyTorch's default, the padding counts as zeros in the mean.
 */
public class AvgPool2d extends Module {
    private final int[] kernelSize;
    private final int[] stride;
    private final int[] padding;
    private final boolean ceilMode;
    private final boolean countIncludePad;

    /** Squares side by side: the stride is the kernel size, as in PyTorch. */
    public AvgPool2d(int kernelSize) {
        this(new int[] {kernelSize}, new int[] {kernelSize}, new int[] {0}, false, true);
    }

    /** Every setting as one number for both sides or two (height, width), in PyTorch's order. */
    public AvgPool2d(int[] kernelSize, int[] stride, int[] padding, boolean ceilMode, boolean countIncludePad) {
        this.kernelSize = Convolution.pair(kernelSize);
        this.stride = Convolution.pair(stride);
        this.padding = Convolution.pair(padding);
        this.ceilMode = ceilMode;
        this.countIncludePad = countIncludePad;
        new Pooling.Settings(this.kernelSize, this.stride, this.padding, new int[] {1, 1}, ceilMode);
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.avgPool2d(x, kernelSize, stride, padding, ceilMode, countIncludePad);
    }
}
