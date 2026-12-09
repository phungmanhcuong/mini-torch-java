package minitorch.nn;

import minitorch.Tensor;

/**
 * The transposed convolution on images (PyTorch: {@code torch.nn.ConvTranspose2d}), the way back of a
 * {@link Conv2d}: it makes images bigger, as in the decoder of an autoencoder. The weight has the shape
 * (in channels, out channels / groups, kernel height, kernel width); a new side is
 * (size - 1) * stride - 2 * padding + dilation * (kernel - 1) + outputPadding + 1. Each setting is one number for
 * both sides or two (height, width).
 */
public class ConvTranspose2d extends ConvLayer {
    private final int[] stride;
    private final int[] padding;
    private final int[] outputPadding;
    private final int groups;
    private final int[] dilation;

    /** A square kernel, stride 1, no padding, one group, with a bias. */
    public ConvTranspose2d(int inChannels, int outChannels, int kernelSize) {
        this(inChannels, outChannels, new int[] {kernelSize}, new int[] {1}, new int[] {0}, new int[] {0}, 1, true,
             new int[] {1});
    }

    /** A square kernel, in PyTorch's order: stride, padding, output padding, groups, bias, dilation. */
    public ConvTranspose2d(int inChannels, int outChannels, int kernelSize, int stride, int padding,
                           int outputPadding, int groups, boolean bias, int dilation) {
        this(inChannels, outChannels, new int[] {kernelSize}, new int[] {stride}, new int[] {padding},
             new int[] {outputPadding}, groups, bias, new int[] {dilation});
    }

    public ConvTranspose2d(int inChannels, int outChannels, int[] kernelSize, int[] stride, int[] padding,
                           int[] outputPadding, int groups, boolean bias, int[] dilation) {
        super(inChannels, outChannels, groups, shape(inChannels, outChannels / Math.max(1, groups), kernelSize),
              outChannels, bias);
        this.stride = Convolution.pair(stride);
        this.padding = Convolution.pair(padding);
        this.outputPadding = Convolution.pair(outputPadding);
        this.groups = groups;
        this.dilation = Convolution.pair(dilation);
        new Convolution.Settings(Convolution.pair(kernelSize), this.stride, this.padding, this.dilation, groups);
    }

    static int[] shape(int first, int second, int[] kernelSize) {
        int[] kernel = Convolution.pair(kernelSize);
        return new int[] {first, second, kernel[0], kernel[1]};
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.convTranspose2d(x, weight(), bias(), stride, padding, outputPadding, groups, dilation);
    }
}
