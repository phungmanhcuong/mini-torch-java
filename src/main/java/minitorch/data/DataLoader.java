package minitorch.data;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.function.Function;

import minitorch.Generator;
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
 * With {@code shuffle}, every pass over the loader (every "epoch") uses a new random order. The order is PyTorch's
 * for the same seed: after {@code Torch.manualSeed(s)} here and {@code torch.manual_seed(s)} in Python, or with a
 * {@link Generator} of the same seed. As in PyTorch, every pass also takes one number from the generator (PyTorch's
 * seed for worker processes, unused here), so the numbers drawn afterwards match PyTorch's too. The last batch is
 * smaller when the examples do not divide evenly, unless {@code dropLast}.
 *
 * <p>For the other settings, use the builder:
 *
 * <pre>
 * DataLoader loader = DataLoader.builder(dataset).batchSize(32).shuffle(true).dropLast(true)
 *     .generator(new Generator(0)).build();
 * DataLoader weighted = DataLoader.builder(dataset).batchSize(32)
 *     .sampler(new WeightedRandomSampler(weights, 1000)).build();
 * </pre>
 *
 * There are no worker processes ({@code num_workers}) and no memory pinning; the batches are made one by one when
 * asked for.
 */
public class DataLoader implements Iterable<Tensor[]> {
    private final Dataset dataset;
    private final BatchSampler batchSampler;
    private final Function<List<Tensor[]>, Tensor[]> collate;
    private final Generator generator;

    /** In the dataset's own order, without shuffling. */
    public DataLoader(Dataset dataset, int batchSize) {
        this(dataset, batchSize, false);
    }

    public DataLoader(Dataset dataset, int batchSize, boolean shuffle) {
        this(builder(dataset).batchSize(batchSize).shuffle(shuffle));
    }

    private DataLoader(Builder settings) {
        this.dataset = settings.dataset;
        this.generator = settings.generator;
        this.collate = settings.collate;
        if (settings.batchSampler != null) {
            if (settings.batchSize != 1 || settings.shuffle || settings.sampler != null || settings.dropLast) {
                throw new IllegalArgumentException("a batch sampler cannot go with a batch size, shuffle, a sampler "
                                                   + "or dropLast (PyTorch refuses it too)");
            }
            this.batchSampler = settings.batchSampler;
            return;
        }
        if (settings.batchSize < 1) {
            throw new IllegalArgumentException("the batch size must be at least 1");
        }
        if (settings.shuffle && settings.sampler != null) {
            throw new IllegalArgumentException("a sampler cannot go with shuffle (PyTorch refuses it too)");
        }
        Sampler sampler = settings.sampler;
        if (sampler == null) {
            sampler = settings.shuffle ? shuffled(dataset, generator) : new SequentialSampler(dataset);
        }
        this.batchSampler = new BatchSampler(sampler, settings.batchSize, settings.dropLast);
    }

    private static Sampler shuffled(Dataset dataset, Generator generator) {
        if (dataset.size() == 0) {
            throw new IllegalArgumentException("there is nothing to shuffle: the dataset is empty (PyTorch refuses "
                                               + "this too)");
        }
        return new RandomSampler(dataset, false, -1, generator);
    }

    /** All the settings, with PyTorch's defaults: batches of 1, in order, the last one kept, stacked. */
    public static Builder builder(Dataset dataset) {
        return new Builder(dataset);
    }

    /**
     * PyTorch's {@code default_collate} for examples of tensors: the first tensors of all the examples stacked along
     * a new first axis, then the second ones, and so on.
     */
    public static Tensor[] stack(List<Tensor[]> examples) {
        List<List<Tensor>> columns = new ArrayList<>();
        for (int e = 0; e < examples.size(); e++) {
            Tensor[] example = examples.get(e);
            if (e > 0 && example.length != columns.size()) {
                throw new IllegalStateException("example " + e + " of the batch has " + example.length + " tensors, "
                                                + "the one before it " + columns.size());
            }
            for (int t = 0; t < example.length; t++) {
                if (columns.size() <= t) {
                    columns.add(new ArrayList<>());
                }
                columns.get(t).add(example[t]);
            }
        }
        Tensor[] batch = new Tensor[columns.size()];
        for (int t = 0; t < batch.length; t++) {
            batch[t] = Torch.stack(columns.get(t), 0);
        }
        return batch;
    }

    /** How many batches one pass gives (PyTorch: {@code len(loader)}). */
    public int size() {
        return batchSampler.size();
    }

    @Override
    public Iterator<Tensor[]> iterator() {
        (generator != null ? generator : Generator.global()).random64();  // PyTorch's _base_seed, drawn every pass
        Iterator<int[]> batches = batchSampler.iterator();
        return new Iterator<>() {
            @Override
            public boolean hasNext() {
                return batches.hasNext();
            }

            @Override
            public Tensor[] next() {
                if (!hasNext()) {
                    throw new NoSuchElementException();
                }
                List<Tensor[]> examples = new ArrayList<>();
                for (int index : batches.next()) {
                    examples.add(dataset.get(index));
                }
                return collate.apply(examples);
            }
        };
    }

    /** The settings of a {@link DataLoader}, named as in PyTorch. */
    public static final class Builder {
        private final Dataset dataset;
        private int batchSize = 1;
        private boolean shuffle;
        private Sampler sampler;
        private BatchSampler batchSampler;
        private boolean dropLast;
        private Function<List<Tensor[]>, Tensor[]> collate = DataLoader::stack;
        private Generator generator;

        private Builder(Dataset dataset) {
            this.dataset = dataset;
        }

        public Builder batchSize(int batchSize) {
            this.batchSize = batchSize;
            return this;
        }

        /** A new random order every pass. Cannot go with {@link #sampler}. */
        public Builder shuffle(boolean shuffle) {
            this.shuffle = shuffle;
            return this;
        }

        /** The order of the examples. Cannot go with {@link #shuffle}. */
        public Builder sampler(Sampler sampler) {
            this.sampler = sampler;
            return this;
        }

        /** The batches themselves. Cannot go with a batch size, shuffle, a sampler or dropLast. */
        public Builder batchSampler(BatchSampler batchSampler) {
            this.batchSampler = batchSampler;
            return this;
        }

        /** Leaves out the last batch when it is smaller than the others. */
        public Builder dropLast(boolean dropLast) {
            this.dropLast = dropLast;
            return this;
        }

        /** Turns the examples of a batch into the batch (PyTorch: {@code collate_fn}); by default {@link #stack}. */
        public Builder collate(Function<List<Tensor[]>, Tensor[]> collate) {
            this.collate = collate;
            return this;
        }

        /** Where the shuffled order comes from; null (the default) for the global generator. */
        public Builder generator(Generator generator) {
            this.generator = generator;
            return this;
        }

        public DataLoader build() {
            return new DataLoader(this);
        }
    }
}
