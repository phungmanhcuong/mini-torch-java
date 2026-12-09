package minitorch.data;

import java.util.Arrays;
import java.util.Iterator;

/**
 * Says in which order a dataset's examples are taken (PyTorch: {@code torch.utils.data.Sampler}). Every call of
 * {@link #indices()} is one pass over the data: a random sampler gives a new order each time.
 *
 * <p>Unlike PyTorch, which draws the random numbers of a pass bit by bit while the pass goes on, a sampler here draws
 * them all when the pass starts. The order is the same, unless something else draws from the same generator in the
 * middle of a pass.
 */
public interface Sampler extends Iterable<Integer> {
    /** The indices of one pass, in order (PyTorch: {@code list(iter(sampler))}). */
    int[] indices();

    /** How many indices one pass gives (PyTorch: {@code len(sampler)}). */
    int size();

    @Override
    default Iterator<Integer> iterator() {
        return Arrays.stream(indices()).iterator();
    }
}
