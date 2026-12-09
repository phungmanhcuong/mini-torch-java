package minitorch.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Expected;
import minitorch.Generator;
import minitorch.Tensor;
import minitorch.Torch;
import minitorch.io.Json;

import org.junit.jupiter.api.Test;

/**
 * The generator, the samplers, randomSplit and the loader give PyTorch's numbers and orders for the same seed: the
 * cases in src/test/resources/parity/data/data.json, written by tools/record_data_parity.py. Where a case used
 * PyTorch's global generator, the next randperm(10) must match too, so exactly as many numbers were used up.
 */
class DataParityTest {
    private static final Map<String, Map<String, Object>> CASES = cases();

    private static Map<String, Map<String, Object>> cases() {
        try (InputStream in = DataParityTest.class.getResourceAsStream("/parity/data/data.json")) {
            Map<String, Map<String, Object>> byName = new LinkedHashMap<>();
            Object file = Json.parse(new String(in.readAllBytes(), StandardCharsets.UTF_8));
            for (Object item : Expected.list(Expected.map(file).get("cases"))) {
                byName.put((String) Expected.map(item).get("name"), Expected.map(item));
            }
            return byName;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static Map<String, Object> at(String name) {
        return CASES.get(name);
    }

    private static Generator seeded(String name) {
        return new Generator(((Number) at(name).get("seed")).longValue());
    }

    private static void startGlobal(String name) {
        Torch.manualSeed(((Number) at(name).get("global_seed")).longValue());
    }

    private static int[] ints(Object numbers) {
        return Expected.ints(numbers);
    }

    private static int[][] rows(Object lists) {
        List<Object> all = Expected.list(lists);
        int[][] out = new int[all.size()][];
        for (int i = 0; i < out.length; i++) {
            out[i] = ints(all.get(i));
        }
        return out;
    }

    private static double[] weights(String name) {
        List<Object> all = Expected.list(at(name).get("weights"));
        double[] out = new double[all.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = ((Number) all.get(i)).doubleValue();
        }
        return out;
    }

    /** The global generator is where PyTorch's is after the case. */
    private static void assertSameAfter(String name) {
        assertArrayEquals(ints(at(name).get("after")), Generator.global().randperm(10),
                          name + ": as many random numbers used up as in PyTorch");
    }

    private static Dataset numbers(int count) {
        return new TensorDataset(Torch.arange(count));
    }

    private static int[][] batches(DataLoader loader) {
        List<int[]> out = new ArrayList<>();
        for (Tensor[] batch : loader) {
            float[] values = batch[0].data();
            int[] row = new int[values.length];
            for (int i = 0; i < row.length; i++) {
                row[i] = (int) values[i];
            }
            out.add(row);
        }
        return out.toArray(new int[0][]);
    }

    @Test
    void theGeneratorGivesPyTorchsPermutationsWholeNumbersAndPicks() {
        Generator g = seeded("randperm");
        int[] sizes = ints(at("randperm").get("n"));
        int[][] expected = rows(at("randperm").get("out"));
        for (int i = 0; i < sizes.length; i++) {
            assertArrayEquals(expected[i], g.randperm(sizes[i]), "randperm(" + sizes[i] + ")");
        }
        Generator fresh = new Generator();
        assertEquals(((Number) at("default_seed").get("initial_seed")).longValue(), fresh.initialSeed());
        assertArrayEquals(ints(at("default_seed").get("out")), fresh.randperm(20), "a new torch.Generator()");
        assertArrayEquals(ints(at("randint").get("out")), seeded("randint").randint(13, 40));
        Generator longs = seeded("int64");
        for (Object value : Expected.list(at("int64").get("out"))) {
            assertEquals(Long.parseLong((String) value), longs.randomLong(), "int64 random_()");
        }
        assertArrayEquals(ints(at("big_seed").get("out")), seeded("big_seed").randperm(10),
                          "a seed above 2^32 is cut to its lower 32 bits, as in PyTorch");
        assertArrayEquals(ints(at("multinomial_with").get("out")),
                          seeded("multinomial_with").multinomial(weights("multinomial_with"), 30, true));
        Generator picks = seeded("multinomial_without");
        for (int[] expectedPicks : rows(at("multinomial_without").get("out"))) {
            assertArrayEquals(expectedPicks, picks.multinomial(weights("multinomial_without"), expectedPicks.length,
                                                               false), "multinomial without replacement");
        }
    }

    @Test
    void theSamplersGivePyTorchsOrders() {
        Dataset ten = numbers(10);
        RandomSampler random = new RandomSampler(ten, false, -1, seeded("random"));
        int[][] passes = rows(at("random").get("out"));
        assertArrayEquals(passes[0], random.indices());
        assertArrayEquals(passes[1], random.indices(), "a new order every pass");
        assertArrayEquals(ints(at("random_more").get("out")),
                          new RandomSampler(ten, false, 25, seeded("random_more")).indices());
        assertArrayEquals(ints(at("random_replacement").get("out")),
                          new RandomSampler(ten, true, 70, seeded("random_replacement")).indices());
        startGlobal("random_global");
        assertArrayEquals(ints(at("random_global").get("out")), new RandomSampler(ten).indices());
        assertSameAfter("random_global");
        assertArrayEquals(ints(at("subset_random").get("out")),
                          new SubsetRandomSampler(ints(at("subset_random").get("indices")),
                                                  seeded("subset_random")).indices());
        assertArrayEquals(ints(at("weighted").get("out")),
                          new WeightedRandomSampler(weights("weighted"), 12, true, seeded("weighted")).indices());
        assertArrayEquals(ints(at("weighted_without").get("out")),
                          new WeightedRandomSampler(weights("weighted_without"), 5, false,
                                                    seeded("weighted_without")).indices());
        startGlobal("weighted_global");
        assertArrayEquals(ints(at("weighted_global").get("out")),
                          new WeightedRandomSampler(weights("weighted_global"), 8).indices());
        assertSameAfter("weighted_global");
        BatchSampler batches = new BatchSampler(new SequentialSampler(ten), 4, false);
        assertArrayEquals(rows(at("batch").get("out")), batches.batches().toArray(new int[0][]));
        assertEquals(3, batches.size());
        BatchSampler dropped = new BatchSampler(new SequentialSampler(ten), 4, true);
        assertArrayEquals(rows(at("batch_drop_last").get("out")), dropped.batches().toArray(new int[0][]));
        assertEquals(2, dropped.size());
    }

    @Test
    void randomSplitGivesPyTorchsParts() {
        for (String name : List.of("split_lengths", "split_fractions", "split_fractions_round", "split_global")) {
            Map<String, Object> c = at(name);
            Dataset data = numbers(((Number) c.get("n")).intValue());
            List<Object> lengths = Expected.list(c.get("lengths"));
            Generator g = null;
            if (c.containsKey("seed")) {
                g = seeded(name);
            } else {
                startGlobal(name);
            }
            List<Subset> parts;
            if (lengths.get(0) instanceof Double) {
                double[] fractions = new double[lengths.size()];
                for (int i = 0; i < fractions.length; i++) {
                    fractions[i] = ((Number) lengths.get(i)).doubleValue();
                }
                parts = Datasets.randomSplit(data, fractions, g);
            } else {
                parts = Datasets.randomSplit(data, ints(lengths), g);
            }
            int[][] expected = rows(c.get("out"));
            assertEquals(expected.length, parts.size(), name);
            for (int p = 0; p < expected.length; p++) {
                assertArrayEquals(expected[p], parts.get(p).indices(), name + " part " + p);
            }
            if (g == null) {
                assertSameAfter(name);
            }
        }
    }

    @Test
    void theLoaderGivesPyTorchsBatchesEpochAfterEpoch() {
        for (String name : List.of("shuffle", "shuffle_drop_last", "in_order", "shuffle_generator")) {
            Map<String, Object> c = at(name);
            startGlobal(name);
            DataLoader loader = DataLoader.builder(numbers(10)).batchSize(((Number) c.get("batch_size")).intValue())
                .shuffle((Boolean) c.get("shuffle")).dropLast((Boolean) c.get("drop_last"))
                .generator(c.containsKey("seed") ? seeded(name) : null).build();
            for (Object epoch : Expected.list(c.get("out"))) {
                assertArrayEquals(rows(epoch), batches(loader), name);
            }
            assertSameAfter(name);
        }
        startGlobal("weighted_loader");
        double[] weights = {1, 1, 1, 1, 1, 4, 4, 4, 4, 4};
        DataLoader weighted = DataLoader.builder(numbers(10)).batchSize(5)
            .sampler(new WeightedRandomSampler(weights, 12, true, seeded("weighted_loader"))).build();
        assertArrayEquals(rows(Expected.list(at("weighted_loader").get("out")).get(0)), batches(weighted));
        assertSameAfter("weighted_loader");
        startGlobal("concat_shuffle");
        Dataset joined = new ConcatDataset(List.of(new TensorDataset(Torch.arange(4)),
                                                   new TensorDataset(Torch.arange(3).add(10f))));
        assertArrayEquals(rows(Expected.list(at("concat_shuffle").get("out")).get(0)),
                          batches(new DataLoader(joined, 2, true)));
        assertSameAfter("concat_shuffle");
    }
}
