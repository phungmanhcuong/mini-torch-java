package minitorch.nn;

import java.util.Arrays;

import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

/**
 * Along the last axis: take off the mean, divide by the spread, then scale and shift with two trained weights
 * (PyTorch: {@code torch.nn.LayerNorm(size)}). It keeps the numbers that flow through a deep model in a steady
 * range. With several sizes, the last axes are normalized together as one: {@code new LayerNorm(new int[] {4, 5})}
 * works over the last two axes of (batch, 4, 5), and its weights have the shape (4, 5).
 */
public class LayerNorm extends Module {
    private final Parameter weight;
    private final Parameter bias;
    private final float eps;
    private final Shape normalized;

    public LayerNorm(int normalizedShape) {
        this(normalizedShape, 1e-5);
    }

    public LayerNorm(int normalizedShape, double eps) {
        this(new int[] {normalizedShape}, eps);
    }

    /** Over the last axes, which must have these sizes. */
    public LayerNorm(int[] normalizedShape) {
        this(normalizedShape, 1e-5);
    }

    public LayerNorm(int[] normalizedShape, double eps) {
        if (normalizedShape.length == 0) {
            throw new IllegalArgumentException("LayerNorm needs the size of at least one axis");
        }
        normalized = Shape.of(normalizedShape);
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
        if (normalized.rank() == 1) {
            return Functional.layerNorm(x, weight, bias, eps);
        }
        int front = x.dim() - normalized.rank();
        if (front < 0 || !Shape.of(Arrays.copyOfRange(x.shape().sizes(), front, x.dim()))
            .equals(normalized)) {
            throw new IllegalArgumentException("a LayerNorm over " + normalized + " got the shape " + x.shape());
        }
        // the last axes as one long axis, normalized as usual, and back
        int[] joined = Arrays.copyOf(x.shape().sizes(), front + 1);
        joined[front] = normalized.count();
        int count = normalized.count();
        return Functional.layerNorm(x.reshape(joined), weight.reshape(count), bias.reshape(count), eps)
            .reshape(x.shape());
    }
}
