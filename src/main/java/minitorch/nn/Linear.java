package minitorch.nn;

import minitorch.Tensor;

/**
 * y = x . W^T + b: each output number is a weighted sum of the input numbers, plus a bias
 * (PyTorch: {@code torch.nn.Linear}). The weight has shape (out, in), as in PyTorch; x can have any number of axes
 * in front of its last one.
 *
 * <p>Starting weights are spread evenly between -1/sqrt(in) and 1/sqrt(in), PyTorch's default for this layer.
 */
public class Linear extends Module {
    private final Parameter weight;
    private final Parameter bias;

    public Linear(int inFeatures, int outFeatures) {
        this(inFeatures, outFeatures, true);
    }

    public Linear(int inFeatures, int outFeatures, boolean bias) {
        double bound = inFeatures > 0 ? 1.0 / Math.sqrt(inFeatures) : 0.0;  // no inputs: start at 0, as PyTorch does
        weight = registerParameter("weight", Init.uniform(new Parameter(Tensor.zeros(outFeatures, inFeatures)),
                                                          -bound, bound));
        this.bias = bias
            ? registerParameter("bias", Init.uniform(new Parameter(Tensor.zeros(outFeatures)), -bound, bound))
            : null;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.linear(x, weight, bias);
    }

    public Parameter weight() {
        return weight;
    }

    /** The bias, or null when the layer has none. */
    public Parameter bias() {
        return bias;
    }
}
