package minitorch.nn;

import minitorch.Tensor;

/**
 * What the convolution layers share: the weight and the bias, and PyTorch's starting numbers for both, spread evenly
 * between -1/sqrt(n) and 1/sqrt(n), where n is the number of input numbers one output number sees: the weight's
 * second axis times the kernel's size.
 */
abstract class ConvLayer extends Module {
    private final Parameter weight;
    private final Parameter bias;

    /** {@code shape}: the weight's shape; {@code biasSize}: the number of output channels. */
    ConvLayer(int inChannels, int outChannels, int groups, int[] shape, int biasSize, boolean bias) {
        if (inChannels < 1 || outChannels < 1) {
            throw new IllegalArgumentException("a convolution needs at least one channel in and one out; got "
                                               + inChannels + " and " + outChannels);
        }
        if (groups < 1 || inChannels % groups != 0 || outChannels % groups != 0) {
            throw new IllegalArgumentException("the channels in (" + inChannels + ") and out (" + outChannels
                                               + ") must both be multiples of the groups (" + groups + ")");
        }
        double fanIn = 1;
        for (int axis = 1; axis < shape.length; axis++) {
            fanIn *= shape[axis];
        }
        double bound = 1.0 / Math.sqrt(fanIn);
        weight = registerParameter("weight", Init.uniform(new Parameter(Tensor.zeros(shape)), -bound, bound));
        this.bias = bias
            ? registerParameter("bias", Init.uniform(new Parameter(Tensor.zeros(biasSize)), -bound, bound))
            : null;
    }

    public Parameter weight() {
        return weight;
    }

    /** The bias, or null when the layer has none. */
    public Parameter bias() {
        return bias;
    }
}
