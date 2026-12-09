package minitorch.data;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;

/**
 * Groups the indices of a sampler into batches (PyTorch: {@code torch.utils.data.BatchSampler}). The last batch is
 * smaller when the indices do not divide evenly, or left out with {@code dropLast}.
 */
public class BatchSampler implements Iterable<int[]> {
    private final Sampler sampler;
    private final int batchSize;
    private final boolean dropLast;

    public BatchSampler(Sampler sampler, int batchSize, boolean dropLast) {
        if (batchSize < 1) {
            throw new IllegalArgumentException("the batch size must be at least 1, got " + batchSize);
        }
        this.sampler = sampler;
        this.batchSize = batchSize;
        this.dropLast = dropLast;
    }

    /** The batches of one pass. */
    public List<int[]> batches() {
        int[] all = sampler.indices();
        List<int[]> batches = new ArrayList<>();
        for (int start = 0; start < all.length; start += batchSize) {
            int end = start + Math.min(batchSize, all.length - start);
            if (end - start == batchSize || !dropLast) {
                batches.add(Arrays.copyOfRange(all, start, end));
            }
        }
        return batches;
    }

    /** How many batches one pass gives (PyTorch: {@code len(batch_sampler)}). */
    public int size() {
        int count = sampler.size();
        if (dropLast) {
            return count / batchSize;
        }
        return count == 0 ? 0 : 1 + (count - 1) / batchSize;  // written so that a huge batch size cannot overflow
    }

    @Override
    public Iterator<int[]> iterator() {
        return batches().iterator();
    }
}
