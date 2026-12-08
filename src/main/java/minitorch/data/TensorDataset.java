package minitorch.data;

import minitorch.Tensor;

/**
 * Examples kept as whole tensors, where the first axis counts the examples: inputs of shape (1000, 64) and answers
 * of shape (1000) are 1000 examples (PyTorch: {@code torch.utils.data.TensorDataset}).
 */
public class TensorDataset implements Dataset {
    private final Tensor[] tensors;

    public TensorDataset(Tensor... tensors) {
        if (tensors.length == 0 || tensors[0].dim() == 0) {
            throw new IllegalArgumentException("a dataset needs at least one tensor with a first axis");
        }
        for (Tensor tensor : tensors) {
            if (tensor.dim() == 0 || tensor.size(0) != tensors[0].size(0)) {
                throw new IllegalArgumentException("every tensor must hold as many examples as the first: "
                                                   + tensor.shape() + " against " + tensors[0].shape());
            }
        }
        this.tensors = tensors.clone();
    }

    @Override
    public int size() {
        return tensors[0].size(0);
    }

    @Override
    public Tensor[] get(int index) {
        Tensor[] example = new Tensor[tensors.length];
        for (int t = 0; t < tensors.length; t++) {
            example[t] = tensors[t].slice(0, index, index + 1).squeeze(0);
        }
        return example;
    }
}
