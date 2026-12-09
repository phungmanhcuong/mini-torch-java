package minitorch.nn;

import minitorch.Tensor;

/**
 * A convolution along sequences (PyTorch: {@code torch.nn.Conv1d}): input (batch, in channels, length), output
 * (batch, out channels, new length), where the new length is
 * floor((length + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1. The weight has the shape
 * (out channels, in channels / groups, kernel). Starting numbers as in PyTorch.
 */
public class Conv1d extends ConvLayer {
    private final int stride;
    private final int padding;
    private final int dilation;
    private final int groups;

    /** Stride 1, no padding, no dilation, one group, with a bias. */
    public Conv1d(int inChannels, int outChannels, int kernelSize) {
        this(inChannels, outChannels, kernelSize, 1, 0, 1, 1, true);
    }

    /** In PyTorch's order: stride, padding, dilation, groups, bias. */
    public Conv1d(int inChannels, int outChannels, int kernelSize, int stride, int padding, int dilation, int groups,
                  boolean bias) {
        super(inChannels, outChannels, groups, new int[] {outChannels, inChannels / Math.max(1, groups), kernelSize},
              outChannels, bias);
        new Convolution.Settings(new int[] {1, kernelSize}, new int[] {1, stride}, new int[] {0, padding},
                                 new int[] {1, dilation}, groups);  // refuses settings that make no sense
        this.stride = stride;
        this.padding = padding;
        this.dilation = dilation;
        this.groups = groups;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.conv1d(x, weight(), bias(), stride, padding, dilation, groups);
    }
}
