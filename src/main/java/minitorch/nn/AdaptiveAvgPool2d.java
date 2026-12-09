package minitorch.nn;

import minitorch.Tensor;

/**
 * The mean over windows that split each image into a fixed number of rows and columns of parts, whatever the
 * image's size (PyTorch: {@code torch.nn.AdaptiveAvgPool2d}); {@code new AdaptiveAvgPool2d(1)} is the mean of each
 * channel, the usual last step before a classifier.
 */
public class AdaptiveAvgPool2d extends Module {
    private final int[] outputSize;

    /** One number for both sides, or two (height, width). */
    public AdaptiveAvgPool2d(int... outputSize) {
        this.outputSize = Convolution.pair(outputSize);
        if (this.outputSize[0] < 1 || this.outputSize[1] < 1) {
            throw new IllegalArgumentException("adaptive pooling needs an output of at least one place");
        }
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.adaptiveAvgPool2d(x, outputSize);
    }
}
