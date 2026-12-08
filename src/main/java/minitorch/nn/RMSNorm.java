package minitorch.nn;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * Along the last axis: divides the numbers by their root mean square, then multiplies them by trained weights
 * (PyTorch: {@code torch.nn.RMSNorm(size, eps)}):
 *
 * <pre>
 * y = x / sqrt(mean(x * x) + eps) * weight
 * </pre>
 *
 * A simpler relative of {@link LayerNorm}: it does not take the mean off and has no bias. Llama-style language
 * models use it. Only one normalized axis, the last, is supported; the eps must be given (PyTorch's default, "the
 * smallest step of the number type", is not copied).
 */
public class RMSNorm extends Module {
    private final Parameter weight;
    private final float eps;

    public RMSNorm(int normalizedShape, double eps) {
        weight = registerParameter("weight", new Parameter(Torch.ones(normalizedShape)));
        this.eps = (float) eps;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.rmsNorm(x, weight, eps);
    }

    public Parameter weight() {
        return weight;
    }
}
