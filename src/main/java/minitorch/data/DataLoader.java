package minitorch.data;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * Hands out a dataset in batches (PyTorch: {@code torch.utils.data.DataLoader}):
 *
 * <pre>
 * for (Tensor[] batch : new DataLoader(dataset, 32, true)) {
 *     Tensor inputs = batch[0];   // 32 inputs stacked along a new first axis
 *     Tensor answers = batch[1];
 * }
 * </pre>
 *
 * With {@code shuffle}, every pass over the loader (every "epoch") uses a new random order, from the generator that
 * {@link Torch#manualSeed} restarts. The last batch is smaller when the examples do not divide evenly.
 */
public class DataLoader implements Iterable<Tensor[]> {
    private final Dataset dataset;
    private final int batchSize;
    private final boolean shuffle;

    /** In the dataset's own order, without shuffling. */
    public DataLoader(Dataset dataset, int batchSize) {
        this(dataset, batchSize, false);
    }

    public DataLoader(Dataset dataset, int batchSize, boolean shuffle) {
        if (batchSize < 1) {
            throw new IllegalArgumentException("the batch size must be at least 1");
        }
        if (shuffle && dataset.size() == 0) {
            throw new IllegalArgumentException("there is nothing to shuffle: the dataset is empty (PyTorch refuses "
                                               + "this too)");
        }
        this.dataset = dataset;
        this.batchSize = batchSize;
        this.shuffle = shuffle;
    }

    /** How many batches one pass gives (PyTorch: {@code len(loader)}). */
    public int size() {
        int count = dataset.size();
        return count == 0 ? 0 : 1 + (count - 1) / batchSize;  // written so that a huge batch size cannot overflow
    }

    @Override
    public Iterator<Tensor[]> iterator() {
        int count = dataset.size();
        int[] order = shuffle ? Torch.randperm(count) : null;
        return new Iterator<>() {
            private int next;

            @Override
            public boolean hasNext() {
                return next < count;
            }

            @Override
            public Tensor[] next() {
                if (!hasNext()) {
                    throw new NoSuchElementException();
                }
                int end = next + Math.min(count - next, batchSize);
                List<List<Tensor>> columns = new ArrayList<>();
                for (int i = next; i < end; i++) {
                    Tensor[] example = dataset.get(order == null ? i : order[i]);
                    if (i > next && example.length != columns.size()) {
                        throw new IllegalStateException("example " + i + " has " + example.length + " tensors, the "
                                                        + "one before it " + columns.size());
                    }
                    for (int t = 0; t < example.length; t++) {
                        if (columns.size() <= t) {
                            columns.add(new ArrayList<>());
                        }
                        columns.get(t).add(example[t]);
                    }
                }
                next = end;
                Tensor[] batch = new Tensor[columns.size()];
                for (int t = 0; t < batch.length; t++) {
                    batch[t] = Torch.stack(columns.get(t), 0);
                }
                return batch;
            }
        };
    }
}
