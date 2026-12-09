package minitorch.data;

import java.util.List;

import minitorch.Tensor;

/** Several datasets one after another, as one (PyTorch: {@code torch.utils.data.ConcatDataset}). */
public class ConcatDataset implements Dataset {
    private final List<Dataset> datasets;
    private final int[] ends;

    public ConcatDataset(List<? extends Dataset> datasets) {
        if (datasets.isEmpty()) {
            throw new IllegalArgumentException("at least one dataset is needed (PyTorch refuses an empty list too)");
        }
        this.datasets = List.copyOf(datasets);
        this.ends = new int[datasets.size()];
        long total = 0;
        for (int d = 0; d < ends.length; d++) {
            total += datasets.get(d).size();
            if (total > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("more than " + Integer.MAX_VALUE + " examples in all");
            }
            ends[d] = (int) total;
        }
    }

    /** Where each dataset ends, counted over all of them (PyTorch: {@code cumulative_sizes}). */
    public int[] cumulativeSizes() {
        return ends.clone();
    }

    @Override
    public int size() {
        return ends[ends.length - 1];
    }

    @Override
    public Tensor[] get(int index) {
        if (index < 0 || index >= size()) {
            throw new IndexOutOfBoundsException("index " + index + " in a dataset of " + size());
        }
        int d = 0;
        while (ends[d] <= index) {
            d++;
        }
        return datasets.get(d).get(index - (d == 0 ? 0 : ends[d - 1]));
    }
}
