package minitorch.nn;

import minitorch.Tensor;

/**
 * A layer of two inputs: each output number is a weighted sum over every pair of one number of the first input and
 * one of the second, plus a bias (PyTorch: {@code torch.nn.Bilinear}). The weight has the shape (out, in1, in2).
 *
 * <p>Starting weights and bias are spread evenly between -1/sqrt(in1) and 1/sqrt(in1), PyTorch's default.
 */
public class Bilinear extends Module {
    private final Parameter weight;
    private final Parameter bias;

    public Bilinear(int in1Features, int in2Features, int outFeatures) {
        this(in1Features, in2Features, outFeatures, true);
    }

    public Bilinear(int in1Features, int in2Features, int outFeatures, boolean bias) {
        if (in1Features < 1 || in2Features < 1) {
            throw new IllegalArgumentException("a Bilinear layer needs at least one number in each input; got "
                                               + in1Features + " and " + in2Features);
        }
        double bound = 1.0 / Math.sqrt(in1Features);
        weight = registerParameter("weight", Init.uniform(
            new Parameter(Tensor.zeros(outFeatures, in1Features, in2Features)), -bound, bound));
        this.bias = bias
            ? registerParameter("bias", Init.uniform(new Parameter(Tensor.zeros(outFeatures)), -bound, bound))
            : null;
    }

    /** The two inputs have the same axes in front of their last one: (..., in1) and (..., in2) give (..., out). */
    public Tensor forward(Tensor first, Tensor second) {
        return Functional.bilinear(first, second, weight, bias);
    }

    /** Refused: this layer needs two inputs. */
    @Override
    public Tensor forward(Tensor x) {
        throw new UnsupportedOperationException("a Bilinear layer needs two inputs: forward(first, second)");
    }

    public Parameter weight() {
        return weight;
    }

    /** The bias, or null when the layer has none. */
    public Parameter bias() {
        return bias;
    }
}
