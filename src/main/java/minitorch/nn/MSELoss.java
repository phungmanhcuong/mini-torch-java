package minitorch.nn;

import minitorch.Tensor;

/** The mean of the squared differences between two tensors (PyTorch: {@code torch.nn.MSELoss}). */
public class MSELoss {
    public Tensor forward(Tensor input, Tensor target) {
        return Functional.mseLoss(input, target);
    }
}
