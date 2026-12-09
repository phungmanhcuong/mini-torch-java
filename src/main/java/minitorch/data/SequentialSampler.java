package minitorch.data;

/** 0, 1, 2, ... in order, once each (PyTorch: {@code torch.utils.data.SequentialSampler}). */
public class SequentialSampler implements Sampler {
    private final Dataset dataset;

    public SequentialSampler(Dataset dataset) {
        this.dataset = dataset;
    }

    @Override
    public int[] indices() {
        int[] all = new int[dataset.size()];
        for (int i = 0; i < all.length; i++) {
            all[i] = i;
        }
        return all;
    }

    @Override
    public int size() {
        return dataset.size();
    }
}
