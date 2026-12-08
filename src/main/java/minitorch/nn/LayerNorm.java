package minitorch.nn;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * Along the last axis: take off the mean, divide by the spread, then scale and shift with two trained weights
 * (PyTorch: {@code torch.nn.LayerNorm(size)}). It keeps the numbers that flow through a deep model in a steady
 * range. Only one normalized axis, the last, is supported.
 */
public class LayerNorm extends Module {
    private final Parameter weight;
    private final Parameter bias;
    private final float eps;

    public LayerNorm(int normalizedShape) {
        this(normalizedShape, 1e-5);
    }

    public LayerNorm(int normalizedShape, double eps) {
        weight = registerParameter("weight", new Parameter(Torch.ones(normalizedShape)));
        bias = registerParameter("bias", new Parameter(Torch.zeros(normalizedShape)));
        this.eps = (float) eps;
    }

    public Parameter weight() {
        return weight;
    }

    public Parameter bias() {
        return bias;
    }

    @Override
    public Tensor forward(Tensor x) {
        if (x.dim() == 0 || x.size(-1) != weight.numel()) {
            throw new IllegalArgumentException("LayerNorm(" + weight.numel() + ") got the shape " + x.shape());
        }
        Tensor centered = x.sub(x.mean(-1, true));
        Tensor variance = centered.mul(centered).mean(-1, true);
        return centered.div(variance.add(eps).sqrt()).mul(weight).add(bias);
    }
}
