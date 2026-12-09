package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;

import org.junit.jupiter.api.Test;

/**
 * Random tensors: mostly Java's generator, not PyTorch's, so the checks are what PyTorch promises: the same seed gives
 * the same numbers, the kinds and ranges are right, and the shares come out as asked (within 4 spreads of chance).
 * Whole numbers, orders and picks from a {@link Generator} are PyTorch's own, and checked against them.
 */
class RandomTest {
    @Test
    void aGeneratorOfOnesOwnRepeatsItselfAndLeavesTheSharedOneAlone() {
        Generator g = new Generator().manualSeed(42);
        assertEquals(42, g.initialSeed());
        Tensor first = Torch.randn(g, 5);
        g.manualSeed(42);
        assertArrayEquals(first.data(), Torch.randn(g, 5).data());
        assertEquals(Generator.DEFAULT_SEED, new Generator().initialSeed(), "PyTorch's default seed");
        Torch.manualSeed(7);
        Tensor shared = Torch.rand(3);
        Torch.manualSeed(7);
        Torch.rand(new Generator(1), 100);
        assertArrayEquals(shared.data(), Torch.rand(3).data(), "drawing from g does not move the shared generator");
    }

    @Test
    void wholeNumbersOrdersAndPicksFromAGeneratorArePyTorchs() {
        // PyTorch 2.15: g = torch.Generator(); g.manual_seed(5) before each line
        Generator g = new Generator();
        g.manualSeed(5);
        assertArrayEquals(new long[] {-1, 2, 0, -2, -1, -2, 0, 1}, Torch.randint(g, -2, 3, 8).toLongArray());
        g.manualSeed(5);
        assertArrayEquals(new long[] {425438759118L, 1030067709629L, 989404716150L},
                          Torch.randint(g, 0, 1L << 40, 3).toLongArray());
        g.manualSeed(5);
        assertArrayEquals(new int[] {1, 4, 9, 6, 3, 5, 0, 2, 8, 7}, Torch.randperm(g, 10));
        g.manualSeed(5);
        assertArrayEquals(new long[] {2, 2, 2, 2, 2, 3},
                          Torch.multinomial(g, Torch.tensor(1f, 0f, 3f, 2f), 6, true).toLongArray());
        g.manualSeed(5);
        Tensor rows = Torch.multinomial(g, Torch.tensor(new float[] {1, 2, 3, 2, 4, 1, 1, 1}, 2, 4), 3, false);
        assertArrayEquals(new long[] {2, 1, 3, 0, 2, 3}, rows.toLongArray());
    }

    @Test
    void kindsShapesAndRanges() {
        Generator g = new Generator(3);
        Tensor whole = Torch.randint(g, -2, 3, 1000);
        assertEquals(DType.INT64, whole.dtype());
        long[] values = whole.toLongArray();
        assertEquals(-2, Arrays.stream(values).min().getAsLong());
        assertEquals(2, Arrays.stream(values).max().getAsLong());
        assertEquals(Shape.of(2, 3), Torch.randint(0, 5, 2, 3).shape());
        Tensor big = Torch.randint(g, 0, 1L << 40, 10);
        assertTrue(Arrays.stream(big.toLongArray()).allMatch(v -> v >= 0 && v < 1L << 40));
        Tensor doubles = Torch.rand(new int[] {1000}, DType.FLOAT64);
        assertEquals(DType.FLOAT64, doubles.dtype());
        assertTrue(Arrays.stream(doubles.toDoubleArray()).allMatch(v -> v >= 0 && v < 1));
        assertEquals(DType.FLOAT64, Torch.randnLike(doubles).dtype());
        assertEquals(DType.FLOAT32, Torch.randLike(Torch.zeros(2)).dtype());
        assertEquals(DType.FLOAT64, Torch.randn(new int[] {2}, DType.FLOAT64).dtype());
        int[] order = Torch.randperm(g, 50);
        int[] sorted = order.clone();
        Arrays.sort(sorted);
        assertArrayEquals(Torch.arange(0, 50, 1, DType.INT64).toIntArray(), sorted);
    }

    @Test
    void sharesComeOutAsAsked() {
        Generator g = new Generator(11);
        int n = 20000;
        double mean = Torch.normal(g, 3.0, 2.0, n).mean().item();
        assertEquals(3.0, mean, 4 * 2.0 / Math.sqrt(n));
        double spread = Torch.normal(g, 3.0, 2.0, n).std().item();
        assertEquals(2.0, spread, 0.06);
        double ones = Torch.bernoulli(g, Torch.full(new int[] {n}, 0.3)).mean().item();
        assertEquals(0.3, ones, 4 * Math.sqrt(0.3 * 0.7 / n));
        Tensor drawn = Torch.multinomial(g, Torch.tensor(1f, 0f, 3f), n, true);
        assertEquals(DType.INT64, drawn.dtype());
        double third = drawn.eq(2.0).to(DType.FLOAT32).mean().item();
        assertEquals(0.75, third, 4 * Math.sqrt(0.75 * 0.25 / n));
        assertFalse(drawn.eq(1.0).any().toBooleanArray()[0], "a weight of 0 is never drawn");
        Tensor rows = Torch.multinomial(g, Torch.tensor(new float[] {1, 1, 1, 1, 0, 1}, 2, 3), 2, false);
        assertEquals(Shape.of(2, 2), rows.shape());
        long[] picks = rows.toLongArray();
        assertNotEquals(picks[0], picks[1], "without replacement a place comes once");
        assertEquals(Shape.of(1), Torch.multinomial(Torch.tensor(0f, 1f), 1, false).shape());
        assertEquals(Shape.of(3), Torch.bernoulli(Torch.zeros(3)).shape());
        assertEquals(Shape.of(4), Torch.normal(0, 1, 4).shape());
    }

    @Test
    void whatPyTorchRefusesIsRefused() {
        assertThrows(IllegalArgumentException.class, () -> Torch.randint(3, 3, 2));
        assertThrows(IllegalArgumentException.class, () -> Torch.rand(new int[] {2}, DType.INT64));
        assertThrows(IllegalArgumentException.class, () -> Torch.normal(0, -1, 2));
        assertThrows(IllegalArgumentException.class, () -> Torch.bernoulli(Torch.tensor(1.5f)));
        assertThrows(IllegalArgumentException.class, () -> Torch.multinomial(Torch.tensor(1f, 0f), 2, false));
        assertThrows(IllegalArgumentException.class, () -> Torch.multinomial(Torch.tensor(-1f, 2f), 1, true));
        assertThrows(IllegalArgumentException.class, () -> Torch.multinomial(Torch.zeros(1, 1, 2), 1, true));
        assertThrows(IllegalArgumentException.class, () -> Torch.randperm(new Generator(), -1));
        assertThrows(IllegalArgumentException.class, () -> Torch.arange(0, 1, 0));
        assertThrows(IllegalArgumentException.class, () -> Torch.arange(0, 1, -1));
        assertThrows(IllegalArgumentException.class, () -> Torch.arange(0, Double.NaN, 1));
        assertThrows(IllegalArgumentException.class, () -> Torch.linspace(0, 1, -1));
        assertThrows(IllegalArgumentException.class, () -> Torch.linspace(0, 1, 3, DType.INT64));
        assertThrows(IllegalArgumentException.class, () -> Torch.eye(-1));
    }
}
