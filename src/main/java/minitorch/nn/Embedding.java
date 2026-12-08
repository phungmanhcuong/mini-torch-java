package minitorch.nn;

import minitorch.Tensor;

/**
 * A table with one row of numbers for each id: looking up an id gives its row (PyTorch: {@code torch.nn.Embedding}).
 * Starting numbers come from the bell curve with mean 0 and spread 1, as in PyTorch.
 */
public class Embedding extends Module {
    private final Parameter weight;

    public Embedding(int numEmbeddings, int embeddingDim) {
        weight = registerParameter("weight", Init.normal(new Parameter(Tensor.zeros(numEmbeddings, embeddingDim)),
                                                         0.0, 1.0));
    }

    /**
     * The rows for ids given as a tensor of whole numbers: ids of shape (batch, length) give
     * (batch, length, embeddingDim). No gradient flows to the ids.
     */
    @Override
    public Tensor forward(Tensor ids) {
        float[] values = ids.data();
        int[] whole = new int[values.length];
        for (int i = 0; i < whole.length; i++) {
            whole[i] = (int) values[i];
            if (whole[i] != values[i]) {
                throw new IllegalArgumentException("an id must be a whole number, got " + values[i]);
            }
        }
        return forward(whole, ids.shape().sizes());
    }

    /** The rows for ids given as plain whole numbers, row after row, in this shape. */
    public Tensor forward(int[] ids, int... shape) {
        return Functional.embedding(ids, shape, weight);
    }

    public Parameter weight() {
        return weight;
    }
}
