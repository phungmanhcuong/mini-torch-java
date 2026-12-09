package minitorch.nn;

import minitorch.Tensor;

/**
 * A layer of small windows (kernels) that slide over an image and each look for one pattern
 * (PyTorch: {@code torch.nn.Conv2d}). Input (batch, in channels, height, width); output
 * (batch, out channels, new height, new width), where a new side is
 * floor((size + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1.
 *
 * <p>Starting weights are spread evenly between -1/sqrt(n) and 1/sqrt(n), with n = in channels / groups * kernel
 * height * kernel width: PyTorch's default. Stride, padding and dilation may differ between height and width;
 * groups split the channels as in PyTorch.
 */
public class Conv2d extends ConvLayer {
    private final int[] stride;
    private final int[] padding;
    private final int[] dilation;
    private final int groups;

    /** A square kernel, stride 1, no padding, with a bias. */
    public Conv2d(int inChannels, int outChannels, int kernelSize) {
        this(inChannels, outChannels, kernelSize, 1, 0);
    }

    public Conv2d(int inChannels, int outChannels, int kernelSize, int stride, int padding) {
        this(inChannels, outChannels, kernelSize, stride, padding, true);
    }

    /** A square kernel, stride 1, no padding, with or without a bias. */
    public Conv2d(int inChannels, int outChannels, int kernelSize, boolean bias) {
        this(inChannels, outChannels, kernelSize, 1, 0, bias);
    }

    /** A square kernel, with or without a bias, no dilation, one group. */
    public Conv2d(int inChannels, int outChannels, int kernelSize, int stride, int padding, boolean bias) {
        this(inChannels, outChannels, kernelSize, kernelSize, stride, padding, bias);
    }

    /** A kernel that need not be square: its height, then its width. */
    public Conv2d(int inChannels, int outChannels, int kernelHeight, int kernelWidth, int stride, int padding,
                  boolean bias) {
        this(inChannels, outChannels, new int[] {kernelHeight, kernelWidth}, new int[] {stride}, new int[] {padding},
             new int[] {1}, 1, bias);
    }

    /** A square kernel, in PyTorch's order: stride, padding, dilation, groups, bias. */
    public Conv2d(int inChannels, int outChannels, int kernelSize, int stride, int padding, int dilation, int groups,
                  boolean bias) {
        this(inChannels, outChannels, new int[] {kernelSize}, new int[] {stride}, new int[] {padding},
             new int[] {dilation}, groups, bias);
    }

    /** Every setting as one number for both sides or two (height, width), in PyTorch's order. */
    public Conv2d(int inChannels, int outChannels, int[] kernelSize, int[] stride, int[] padding, int[] dilation,
                  int groups, boolean bias) {
        super(inChannels, outChannels, groups,
              ConvTranspose2d.shape(outChannels, inChannels / Math.max(1, groups), kernelSize), outChannels, bias);
        this.stride = Convolution.pair(stride);
        this.padding = Convolution.pair(padding);
        this.dilation = Convolution.pair(dilation);
        this.groups = groups;
        new Convolution.Settings(Convolution.pair(kernelSize), this.stride, this.padding, this.dilation, groups);
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.conv2d(x, weight(), bias(), stride, padding, dilation, groups);
    }
}
