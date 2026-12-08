package minitorch.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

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
