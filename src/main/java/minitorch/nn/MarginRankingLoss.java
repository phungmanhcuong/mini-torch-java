package minitorch.nn;

import minitorch.Tensor;

/** Asks that the first number of a pair be above the second by a margin (label 1), or below it (label -1) (PyTorch: {@code torch.nn.MarginRankingLoss}). */
public class MarginRankingLoss {
    private final double margin;
    private final Reduction reduction;

    /** Margin 0 and the mean: PyTorch's defaults. */
    public MarginRankingLoss() {
        this(0.0, Reduction.MEAN);
    }

    public MarginRankingLoss(double margin, Reduction reduction) {
        this.margin = margin;
        this.reduction = reduction;
    }

    public Tensor forward(Tensor first, Tensor second, Tensor labels) {
        return Functional.marginRankingLoss(first, second, labels, margin, reduction);
    }
}
