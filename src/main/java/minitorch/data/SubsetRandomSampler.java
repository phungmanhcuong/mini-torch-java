package minitorch.data;

import minitorch.Generator;

/** The given indices in a random order, a new one every pass (PyTorch: {@code torch.utils.data.SubsetRandomSampler}). */
public class SubsetRandomSampler implements Sampler {
    private final int[] indices;
    private final Generator generator;

    public SubsetRandomSampler(int[] indices) {
        this(indices, null);
    }

    /** With {@code generator} null, the global generator. */
    public SubsetRandomSampler(int[] indices, Generator generator) {
        this.indices = indices.clone();
        this.generator = generator;
    }

    @Override
    public int[] indices() {
        int[] order = (generator != null ? generator : Generator.global()).randperm(indices.length);
        int[] picked = new int[order.length];
        for (int i = 0; i < order.length; i++) {
            picked[i] = indices[order[i]];
        }
        return picked;
    }

    @Override
    public int size() {
        return indices.length;
    }
}
