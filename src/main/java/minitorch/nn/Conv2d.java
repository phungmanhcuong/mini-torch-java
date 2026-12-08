package minitorch.nn;

import minitorch.Tensor;

/**
 * A layer of small windows (kernels) that slide over an image and each look for one pattern
 * (PyTorch: {@code torch.nn.Conv2d}). Input (batch, in channels, height, width); output
 * (batch, out channels, new height, new width), where a new size is floor((size + 2 * padding - kernel) / stride) + 1.
 *
 * <p>Starting weights are spread evenly between -1/sqrt(n) and 1/sqrt(n), with n = in channels * kernel height *
 * kernel width: PyTorch's default. Not supported: dilation, groups, a different stride or padding per side.
 */
public class Conv2d extends Module {
    private final Parameter weight;
    private final Parameter bias;
    private final int stride;
    private final int padding;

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

    /** A square kernel, with or without a bias. (PyTorch has dilation and groups before the bias; here they are not.) */
    public Conv2d(int inChannels, int outChannels, int kernelSize, int stride, int padding, boolean bias) {
        this(inChannels, outChannels, kernelSize, kernelSize, stride, padding, bias);
    }

    /** A kernel that need not be square: its height, then its width. */
    public Conv2d(int inChannels, int outChannels, int kernelHeight, int kernelWidth, int stride, int padding,
                  boolean bias) {
        Functional.outSize(kernelHeight, kernelHeight, stride, padding);  // refuses a kernel, stride or padding
        Functional.outSize(kernelWidth, kernelWidth, stride, padding);    // that makes no sense
        if (inChannels < 1 || outChannels < 1) {
            throw new IllegalArgumentException("a convolution needs at least one channel in and one out; got "
                                               + inChannels + " and " + outChannels);
        }
        double bound = 1.0 / Math.sqrt((double) inChannels * kernelHeight * kernelWidth);
        weight = registerParameter("weight", Init.uniform(
            new Parameter(Tensor.zeros(outChannels, inChannels, kernelHeight, kernelWidth)), -bound, bound));
        this.bias = bias
            ? registerParameter("bias", Init.uniform(new Parameter(Tensor.zeros(outChannels)), -bound, bound))
            : null;
        this.stride = stride;
        this.padding = padding;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.conv2d(x, weight, bias, stride, padding);
    }

    public Parameter weight() {
        return weight;
    }

    /** The bias, or null when the layer has none. */
    public Parameter bias() {
        return bias;
    }
}
