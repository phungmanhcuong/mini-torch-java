package minitorch.nn;

import minitorch.Tensor;

/**
 * The squared differences between two tensors: their mean (the default), their sum or all of them
 * (PyTorch: {@code torch.nn.MSELoss}).
 */
public class MSELoss {
    private final Reduction reduction;

    public MSELoss() {
        this(Reduction.MEAN);
    }

    public MSELoss(Reduction reduction) {
        this.reduction = reduction;
    }

    public Tensor forward(Tensor input, Tensor target) {
        return Functional.mseLoss(input, target, reduction);
    }
}
