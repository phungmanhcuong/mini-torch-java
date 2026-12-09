package minitorch.nn;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * Normalizes the channels of each item in groups, then scales and shifts each channel with two trained weights
 * (PyTorch: {@code torch.nn.GroupNorm}). Input (batch, channels, ...). It does not look at the other items of the
 * batch, so it works the same in training and in test mode, and with a batch of one. One group is a LayerNorm over
 * the whole item; as many groups as channels is an InstanceNorm.
 */
public class GroupNorm extends Module {
    private final int numGroups;
    private final Parameter weight;
    private final Parameter bias;
    private final double eps;

    public GroupNorm(int numGroups, int numChannels) {
        this(numGroups, numChannels, 1e-5, true);
    }

    /** {@code affine} false: no weight and no bias, only the normalizing. */
    public GroupNorm(int numGroups, int numChannels, double eps, boolean affine) {
        if (numGroups < 1 || numChannels % numGroups != 0) {
            throw new IllegalArgumentException("the channels (" + numChannels + ") must be a multiple of the groups ("
                                               + numGroups + ")");
        }
        this.numGroups = numGroups;
        this.eps = eps;
        weight = affine ? registerParameter("weight", new Parameter(Torch.ones(numChannels))) : null;
        bias = affine ? registerParameter("bias", new Parameter(Torch.zeros(numChannels))) : null;
    }

    @Override
    public Tensor forward(Tensor x) {
        if (x.dim() < 2 || (weight != null && x.size(1) != weight.numel())) {
            throw new IllegalArgumentException("GroupNorm needs the shape (batch, channels, ...) with its number of "
                                               + "channels; got " + x.shape());
        }
        return Functional.groupNorm(x, numGroups, weight, bias, eps);
    }

    /** The weight, or null when the layer was made without (affine false). */
    public Parameter weight() {
        return weight;
    }

    public Parameter bias() {
        return bias;
    }
}
