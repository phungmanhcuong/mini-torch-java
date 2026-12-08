package minitorch.nn;

import minitorch.Tensor;

/**
 * Keeps the biggest number of each small square of an image, so the image gets smaller
 * (PyTorch: {@code torch.nn.MaxPool2d}). Not supported: dilation, ceil mode, kernels that are not square.
 */
public class MaxPool2d extends Module {
    private final int kernelSize;
    private final int stride;
    private final int padding;

    /** Squares side by side: the stride is the kernel size, as in PyTorch. */
    public MaxPool2d(int kernelSize) {
        this(kernelSize, kernelSize, 0);
    }

    public MaxPool2d(int kernelSize, int stride, int padding) {
        Functional.outSize(kernelSize, kernelSize, stride, padding);
        this.kernelSize = kernelSize;
        this.stride = stride;
        this.padding = padding;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.maxPool2d(x, kernelSize, stride, padding);
    }
}
