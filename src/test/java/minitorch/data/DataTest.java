package minitorch.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import minitorch.Generator;
import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.Test;

/** Datasets and the loader that hands them out in batches. */
class DataTest {
    private static TensorDataset ten() {
        Tensor inputs = Torch.arange(20).reshape(10, 2);  // example i is (2i, 2i + 1)
        Tensor answers = Torch.arange(10);
        return new TensorDataset(inputs, answers);
    }

    @Test
    void aDatasetGivesOneExampleAtATime() {
        TensorDataset data = ten();
        assertEquals(10, data.size());
        Tensor[] example = data.get(3);
        assertArrayEquals(new float[] {6f, 7f}, example[0].data());
        assertEquals(Shape.of(), example[1].shape());
        assertEquals(3f, example[1].item());
        assertThrows(IllegalArgumentException.class, () -> new TensorDataset(Torch.zeros(3, 2), Torch.zeros(4)));
        assertThrows(IllegalArgumentException.class, TensorDataset::new);
    }

    @Test
    void withoutShufflingTheBatchesComeInOrderAndTheLastIsSmaller() {
        DataLoader loader = new DataLoader(ten(), 4, false);
        assertEquals(3, loader.size());
        List<Tensor[]> batches = new ArrayList<>();
        loader.forEach(batches::add);
        assertEquals(3, batches.size());
        assertEquals(Shape.of(4, 2), batches.get(0)[0].shape());
        assertEquals(Shape.of(4), batches.get(0)[1].shape());
        assertArrayEquals(new float[] {0f, 1f, 2f, 3f}, batches.get(0)[1].data());
        assertArrayEquals(new float[] {8f, 9f}, batches.get(2)[1].data());
        assertArrayEquals(new float[] {16f, 17f, 18f, 19f}, batches.get(2)[0].data());
        assertThrows(IllegalArgumentException.class, () -> new DataLoader(ten(), 0, false));
        TensorDataset none = new TensorDataset(Torch.zeros(0, 4));
        assertThrows(IllegalArgumentException.class, () -> new DataLoader(none, 2, true), "PyTorch refuses it too");
        assertFalse(new DataLoader(none, 2).iterator().hasNext(), "without shuffling: no batches, as in PyTorch");
        DataLoader huge = new DataLoader(ten(), Integer.MAX_VALUE, false);
        assertEquals(1, huge.size(), "PyTorch: len(DataLoader(ds, batch_size=2**31 - 1)) is 1");
        assertEquals(10, huge.iterator().next()[1].numel());
    }

    @Test
    void shufflingGivesEveryExampleOnceInAnOrderTheSeedFixes() {
        DataLoader loader = new DataLoader(ten(), 3, true);
        Torch.manualSeed(5);
        List<Float> first = answers(loader);
        List<Float> second = answers(loader);
        Torch.manualSeed(5);
        assertEquals(first, answers(loader), "the same seed gives the same order");
        assertFalse(first.equals(second), "each pass has a new order");
        List<Float> sorted = new ArrayList<>(first);
        Collections.sort(sorted);
        assertEquals(List.of(0f, 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f), sorted);
    }

    @Test
    void anExampleKeepsItsInputAndItsAnswerTogether() {
        Torch.manualSeed(3);
        for (Tensor[] batch : new DataLoader(ten(), 4, true)) {
            for (int row = 0; row < batch[1].numel(); row++) {
                assertEquals(2 * batch[1].data()[row], batch[0].data()[2 * row]);
            }
        }
    }

    @Test
    void examplesWithDifferentNumbersOfTensorsAreRefused() {
        Dataset ragged = new Dataset() {
            @Override
            public int size() {
                return 2;
            }

            @Override
            public Tensor[] get(int index) {
                return index == 0 ? new Tensor[] {Torch.zeros(1), Torch.zeros(1)} : new Tensor[] {Torch.zeros(1)};
            }
        };
        assertThrows(IllegalStateException.class, () -> new DataLoader(ragged, 2, false).iterator().next());
    }

    @Test
    void subsetsAndJoinedDatasetsPointAtTheRightExamples() {
        Subset some = new Subset(ten(), new int[] {7, 2});
        assertEquals(2, some.size());
        assertEquals(7f, some.get(0)[1].item());
        assertArrayEquals(new int[] {7, 2}, some.indices());
        assertEquals(10, some.dataset().size());
        assertThrows(IndexOutOfBoundsException.class, () -> new Subset(ten(), new int[] {10}));
        assertThrows(IndexOutOfBoundsException.class, () -> new Subset(ten(), new int[] {-1}));
        ConcatDataset joined = new ConcatDataset(List.of(ten(), some, ten()));
        assertEquals(22, joined.size());
        assertArrayEquals(new int[] {10, 12, 22}, joined.cumulativeSizes());
        assertEquals(9f, joined.get(9)[1].item());
        assertEquals(7f, joined.get(10)[1].item());
        assertEquals(2f, joined.get(11)[1].item());
        assertEquals(0f, joined.get(12)[1].item());
        assertThrows(IndexOutOfBoundsException.class, () -> joined.get(22));
        assertThrows(IndexOutOfBoundsException.class, () -> joined.get(-1));
        assertThrows(IllegalArgumentException.class, () -> new ConcatDataset(List.of()));
    }

    @Test
    void randomSplitRefusesSizesThatDoNotFit() {
        Generator g = new Generator(0);
        assertThrows(IllegalArgumentException.class, () -> Datasets.randomSplit(ten(), new int[] {3, 6}, g));
        assertThrows(IllegalArgumentException.class, () -> Datasets.randomSplit(ten(), new int[] {11, -1}, g));
        assertThrows(IllegalArgumentException.class, () -> Datasets.randomSplit(ten(), new double[] {0.5, 0.4}, g));
        assertThrows(IllegalArgumentException.class, () -> Datasets.randomSplit(ten(), new double[] {1.5, -0.5}, g));
        List<Subset> parts = Datasets.randomSplit(ten(), new double[] {0.7, 0.3}, null);
        assertEquals(7, parts.get(0).size());
        assertEquals(3, parts.get(1).size());
    }

    @Test
    void theBuilderTakesPyTorchsSettingsAndRefusesTheSameMixes() {
        DataLoader dropped = DataLoader.builder(ten()).batchSize(4).dropLast(true).build();
        assertEquals(2, dropped.size());
        int batches = 0;
        for (Tensor[] batch : dropped) {
            assertEquals(4, batch[1].numel());
            batches++;
        }
        assertEquals(2, batches);
        assertEquals(10, DataLoader.builder(ten()).build().size(), "batches of 1 by default, as in PyTorch");
        DataLoader byHand = DataLoader.builder(ten())
            .batchSampler(new BatchSampler(new SequentialSampler(ten()), 6, false))
            .collate(examples -> new Tensor[] {Torch.scalar(examples.size())}).build();
        List<Float> sizes = new ArrayList<>();
        for (Tensor[] batch : byHand) {
            sizes.add(batch[0].item());
        }
        assertEquals(List.of(6f, 4f), sizes);
        Sampler order = new SequentialSampler(ten());
        assertThrows(IllegalArgumentException.class,
                     () -> DataLoader.builder(ten()).shuffle(true).sampler(order).build());
        BatchSampler two = new BatchSampler(order, 2, false);
        assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(ten()).batchSampler(two).batchSize(2)
            .build());
        assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(ten()).batchSampler(two).shuffle(true)
            .build());
        assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(ten()).batchSampler(two).sampler(order)
            .build());
        assertThrows(IllegalArgumentException.class, () -> DataLoader.builder(ten()).batchSampler(two).dropLast(true)
            .build());
        assertThrows(IllegalArgumentException.class, () -> new BatchSampler(order, 0, false));
    }

    @Test
    void samplersRefuseNoSamplesAndCountTheirPass() {
        List<Integer> seen = new ArrayList<>();
        new SequentialSampler(ten()).forEach(seen::add);
        assertEquals(List.of(0, 1, 2, 3, 4, 5, 6, 7, 8, 9), seen);
        assertEquals(10, new RandomSampler(ten()).size());
        assertEquals(3, new SubsetRandomSampler(new int[] {4, 5, 6}).size());
        assertEquals(List.of(4, 5, 6), sorted(new SubsetRandomSampler(new int[] {4, 5, 6}).indices()));
        assertEquals(5, new WeightedRandomSampler(new double[] {1, 2}, 5).size());
        assertThrows(IllegalArgumentException.class, () -> new RandomSampler(ten(), true, 0, null));
        assertThrows(IllegalArgumentException.class, () -> new WeightedRandomSampler(new double[] {1}, 0));
        WeightedRandomSampler tooMany = new WeightedRandomSampler(new double[] {1, 0, 2}, 3, false, null);
        assertThrows(IllegalArgumentException.class, tooMany::indices, "only two weights above 0");
        assertThrows(IllegalArgumentException.class,
                     () -> new WeightedRandomSampler(new double[] {1, -1}, 1).indices());
        assertThrows(IllegalArgumentException.class,
                     () -> new WeightedRandomSampler(new double[] {0, 0}, 1).indices());
        assertThrows(IllegalArgumentException.class, () -> new Generator(1).randint(0, 3));
        Generator g = new Generator(3);
        double u = g.nextDouble();
        assertTrue(u >= 0 && u < 1);
        assertEquals(3, g.initialSeed());
        assertEquals(0L, Generator.global().manualSeed(0).initialSeed());
    }

    private static List<Integer> sorted(int[] values) {
        List<Integer> all = new ArrayList<>();
        for (int value : values) {
            all.add(value);
        }
        Collections.sort(all);
        return all;
    }

    private static List<Float> answers(DataLoader loader) {
        List<Float> seen = new ArrayList<>();
        for (Tensor[] batch : loader) {
            for (float answer : batch[1].data()) {
                seen.add(answer);
            }
        }
        return seen;
    }
}
