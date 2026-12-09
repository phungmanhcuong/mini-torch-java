package minitorch;

import java.util.Collections;
import java.util.Map;
import java.util.WeakHashMap;

/**
 * How often the numbers of an array were changed by an in-place operation (PyTorch: the version counter,
 * {@code x._version}). Tensors that share one array (reshape, view, flatten, squeeze, unsqueeze, detach) share its
 * count. An operation that keeps history notes the count of every array its backward step may read: its inputs' and
 * its own. backward() refuses to run that step when one of them changed since, as PyTorch does, instead of giving a
 * wrong gradient.
 *
 * <p>Arrays are counted only once changed: until the first in-place operation the map is empty and costs nothing.
 * The map holds the arrays weakly, so a count goes away with its array.
 */
final class Versions {
    /** Java arrays compare and hash by identity, so this is a weak identity map. */
    private static final Map<Object, int[]> COUNTS = Collections.synchronizedMap(new WeakHashMap<>());

    /** The arrays a backward step may read, and their counts when the step was made; arrays[0] is its own. */
    record Saved(Object[] arrays, int[] counts) {
        /** For a step that never reads its own result (moving numbers, reshape): only the parents count. */
        Saved withoutOwn() {
            Object[] parents = arrays.clone();
            parents[0] = null;
            return new Saved(parents, counts);
        }
    }

    private Versions() {
    }

    static int of(Object array) {
        if (COUNTS.isEmpty()) {
            return 0;
        }
        int[] count = COUNTS.get(array);
        return count == null ? 0 : count[0];
    }

    static void bump(Object array) {
        COUNTS.computeIfAbsent(array, a -> new int[1])[0]++;
    }

    /** The counts, now, of a result's own array and its parents' arrays. */
    static Saved record(Object own, Tensor[] parents) {
        Object[] arrays = new Object[parents.length + 1];
        int[] counts = new int[arrays.length];
        arrays[0] = own;
        counts[0] = of(own);
        for (int p = 0; p < parents.length; p++) {
            arrays[p + 1] = parents[p].array();
            counts[p + 1] = of(arrays[p + 1]);
        }
        return new Saved(arrays, counts);
    }

    /** Refuses a backward step whose numbers were changed in place since it was made. */
    static void check(Saved saved) {
        if (saved == null) {
            return;
        }
        for (int i = 0; i < saved.arrays().length; i++) {
            if (saved.arrays()[i] == null) {
                continue;
            }
            int now = of(saved.arrays()[i]);
            if (now != saved.counts()[i]) {
                throw new IllegalStateException("a tensor that backward() needs was changed by an in-place operation "
                                                + "after it was used (its version is " + now + ", it was "
                                                + saved.counts()[i] + "), as PyTorch refuses too; change a clone() "
                                                + "instead");
            }
        }
    }
}
