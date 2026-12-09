package minitorch.nn;

import minitorch.Tensor;

/**
 * The transposed convolution along sequences (PyTorch: {@code torch.nn.ConvTranspose1d}), the way back of a
 * {@link Conv1d}: it makes sequences longer. The weight has the shape (in channels, out channels / groups, kernel);
 * the new length is (length - 1) * stride - 2 * padding + dilation * (kernel - 1) + outputPadding + 1.
 */
public class ConvTranspose1d extends ConvLayer {
    private final int stride;
    private final int padding;
    private final int outputPadding;
    private final int groups;
    private final int dilation;

    /** Stride 1, no padding, one group, with a bias. */
    public ConvTranspose1d(int inChannels, int outChannels, int kernelSize) {
        this(inChannels, outChannels, kernelSize, 1, 0, 0, 1, true, 1);
    }

    /** In PyTorch's order: stride, padding, output padding, groups, bias, dilation. */
    public ConvTranspose1d(int inChannels, int outChannels, int kernelSize, int stride, int padding,
                           int outputPadding, int groups, boolean bias, int dilation) {
        super(inChannels, outChannels, groups, new int[] {inChannels, outChannels / Math.max(1, groups), kernelSize},
              outChannels, bias);
        new Convolution.Settings(new int[] {1, kernelSize}, new int[] {1, stride}, new int[] {0, padding},
                                 new int[] {1, dilation}, groups);  // refuses settings that make no sense
        this.stride = stride;
        this.padding = padding;
        this.outputPadding = outputPadding;
        this.groups = groups;
        this.dilation = dilation;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.convTranspose1d(x, weight(), bias(), stride, padding, outputPadding, groups, dilation);
    }
}
