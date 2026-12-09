package minitorch.nn;

import minitorch.Tensor;

/** Pulls pairs of rows to point the same way (label 1) or apart (label -1) (PyTorch: {@code torch.nn.CosineEmbeddingLoss}). */
public class CosineEmbeddingLoss {
    private final double margin;
    private final Reduction reduction;

    /** Margin 0 and the mean: PyTorch's defaults. */
    public CosineEmbeddingLoss() {
        this(0.0, Reduction.MEAN);
    }

    public CosineEmbeddingLoss(double margin, Reduction reduction) {
        this.margin = margin;
        this.reduction = reduction;
    }

    public Tensor forward(Tensor first, Tensor second, Tensor labels) {
        return Functional.cosineEmbeddingLoss(first, second, labels, margin, reduction);
    }
}
