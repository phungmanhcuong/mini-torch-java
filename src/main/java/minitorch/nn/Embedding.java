package minitorch.nn;

import java.util.Arrays;

import minitorch.Tensor;

/**
 * A table with one row of numbers for each id: looking up an id gives its row (PyTorch: {@code torch.nn.Embedding}).
 * Starting numbers come from the bell curve with mean 0 and spread 1, as in PyTorch.
 *
 * <p>With a {@code paddingIdx}, that id stands for "nothing here" (the filler at the end of a short sentence): its
 * row starts as zeros and gets no gradient, so it stays as it is.
 */
public class Embedding extends Module {
    private static final int NO_PADDING = Integer.MIN_VALUE;

    private final Parameter weight;
    private final int paddingIdx;

    public Embedding(int numEmbeddings, int embeddingDim) {
        weight = registerParameter("weight", Init.normal(new Parameter(Tensor.zeros(numEmbeddings, embeddingDim)),
                                                         0.0, 1.0));
        paddingIdx = NO_PADDING;
    }

    /** With a padding id; a negative one counts from the end of the table, as in PyTorch. */
    public Embedding(int numEmbeddings, int embeddingDim, int paddingIdx) {
        if (paddingIdx < -numEmbeddings || paddingIdx >= numEmbeddings) {
            throw new IllegalArgumentException("the padding id " + paddingIdx + " is not in a table of "
                                               + numEmbeddings + " rows");
        }
        weight = registerParameter("weight", Init.normal(new Parameter(Tensor.zeros(numEmbeddings, embeddingDim)),
                                                         0.0, 1.0));
        this.paddingIdx = paddingIdx < 0 ? paddingIdx + numEmbeddings : paddingIdx;
        Arrays.fill(weight.data(), this.paddingIdx * embeddingDim, (this.paddingIdx + 1) * embeddingDim, 0f);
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
        return paddingIdx == NO_PADDING ? Functional.embedding(ids, shape, weight)
                                        : Functional.embedding(ids, shape, weight, paddingIdx);
    }

    public Parameter weight() {
        return weight;
    }
}
