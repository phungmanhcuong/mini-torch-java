package minitorch.nn;

import minitorch.Tensor;

/**
 * Keeps the biggest number of each small window of an image, so the image gets smaller
 * (PyTorch: {@code torch.nn.MaxPool2d}), with kernels that need not be square, dilation and ceil mode.
 */
public class MaxPool2d extends Module {
    private final int[] kernelSize;
    private final int[] stride;
    private final int[] padding;
    private final int[] dilation;
    private final boolean ceilMode;

    /** Squares side by side: the stride is the kernel size, as in PyTorch. */
    public MaxPool2d(int kernelSize) {
        this(kernelSize, kernelSize, 0);
    }

    public MaxPool2d(int kernelSize, int stride, int padding) {
        this(new int[] {kernelSize}, new int[] {stride}, new int[] {padding}, new int[] {1}, false);
    }

    /** Every setting as one number for both sides or two (height, width), in PyTorch's order. */
    public MaxPool2d(int[] kernelSize, int[] stride, int[] padding, int[] dilation, boolean ceilMode) {
        this.kernelSize = Convolution.pair(kernelSize);
        this.stride = Convolution.pair(stride);
        this.padding = Convolution.pair(padding);
        this.dilation = Convolution.pair(dilation);
        this.ceilMode = ceilMode;
        new Pooling.Settings(this.kernelSize, this.stride, this.padding, this.dilation, ceilMode);
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.maxPool2d(x, kernelSize, stride, padding, dilation, ceilMode);
    }
}
