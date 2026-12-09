package minitorch.data;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import minitorch.Generator;

/** Ways to cut a dataset into parts. */
public final class Datasets {
    private Datasets() {
    }

    /**
     * Cuts the dataset into parts of these sizes, the examples shuffled first (PyTorch:
     * {@code torch.utils.data.random_split(dataset, lengths, generator)}); the same seed gives PyTorch's parts. With
     * {@code generator} null, the global generator.
     */
    public static List<Subset> randomSplit(Dataset dataset, int[] lengths, Generator generator) {
        long total = 0;
        for (int length : lengths) {
            if (length < 0) {
                throw new IllegalArgumentException("a part cannot have a negative size: " + Arrays.toString(lengths));
            }
            total += length;
        }
        if (total != dataset.size()) {
            throw new IllegalArgumentException("the sizes " + Arrays.toString(lengths) + " add up to " + total
                                               + ", the dataset has " + dataset.size());
        }
        int[] order = (generator != null ? generator : Generator.global()).randperm(dataset.size());
        List<Subset> parts = new ArrayList<>();
        int start = 0;
        for (int length : lengths) {
            parts.add(new Subset(dataset, Arrays.copyOfRange(order, start, start + length)));
            start += length;
        }
        return parts;
    }

    /**
     * Cuts the dataset into parts of these shares, which must add up to 1 (PyTorch: {@code random_split} with
     * fractions). Each part gets the whole number of examples below its share; the examples left over go one each to
     * the first, second, ... part, as in PyTorch.
     */
    public static List<Subset> randomSplit(Dataset dataset, double[] fractions, Generator generator) {
        double sum = 0;
        for (double fraction : fractions) {
            if (!(fraction >= 0 && fraction <= 1)) {
                throw new IllegalArgumentException("every share must be from 0 to 1: " + Arrays.toString(fractions));
            }
            sum += fraction;
        }
        if (Math.abs(sum - 1.0) > 1e-9 || sum > 1.0) {
            throw new IllegalArgumentException("the shares must add up to 1: " + Arrays.toString(fractions));
        }
        int[] lengths = new int[fractions.length];
        int left = dataset.size();
        for (int i = 0; i < lengths.length; i++) {
            lengths[i] = (int) Math.floor(dataset.size() * fractions[i]);
            left -= lengths[i];
        }
        for (int i = 0; i < left; i++) {
            lengths[i % lengths.length]++;
        }
        return randomSplit(dataset, lengths, generator);
    }
}
