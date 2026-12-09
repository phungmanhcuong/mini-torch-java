package minitorch.data;

import minitorch.Tensor;

/** Some examples of a dataset, in a given order (PyTorch: {@code torch.utils.data.Subset}). */
public class Subset implements Dataset {
    private final Dataset dataset;
    private final int[] indices;

    public Subset(Dataset dataset, int[] indices) {
        for (int index : indices) {
            if (index < 0 || index >= dataset.size()) {
                throw new IndexOutOfBoundsException("index " + index + " in a dataset of " + dataset.size());
            }
        }
        this.dataset = dataset;
        this.indices = indices.clone();
    }

    /** The dataset the examples come from (PyTorch: {@code subset.dataset}). */
    public Dataset dataset() {
        return dataset;
    }

    /** Which examples of it, in order (PyTorch: {@code subset.indices}). */
    public int[] indices() {
        return indices.clone();
    }

    @Override
    public int size() {
        return indices.length;
    }

    @Override
    public Tensor[] get(int index) {
        return dataset.get(indices[index]);
    }
}
