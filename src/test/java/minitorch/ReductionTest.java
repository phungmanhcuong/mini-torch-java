package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** The edges of the reductions and sorts: what is refused, one number, and empty axes. */
class ReductionTest {
    private static final Tensor X = Torch.tensor(new float[] {3, 1, 2, 6, 5, 4}, 2, 3);
    private static final Tensor WHOLE = Torch.tensor(new long[] {3, 1, 2});

    @Test
    void whatPyTorchRefusesIsRefused() {
        assertThrows(IllegalArgumentException.class, WHOLE::var);
        assertThrows(IllegalArgumentException.class, WHOLE::norm);
        assertThrows(IllegalArgumentException.class, () -> X.sum(new int[] {1, -1}, false), "an axis twice");
        assertThrows(IllegalArgumentException.class, () -> X.topk(4, 1, true));
        assertThrows(IllegalArgumentException.class, () -> X.topk(-1, 1, true));
        assertThrows(IllegalArgumentException.class, () -> Torch.tensor(new boolean[] {true}).topk(1));
        assertThrows(IllegalStateException.class, () -> Torch.zeros(0).amax(new int[0], false));
        assertThrows(IllegalStateException.class, () -> Torch.zeros(0).argmin());
        assertThrows(IndexOutOfBoundsException.class, () -> X.cumsum(2));
    }

    @Test
    void oneNumberCountsAsOneAxisOfSizeOne() {
        Tensor one = Torch.scalar(2.5);
        assertEquals(2.5f, one.maxWithIndices(0, false).values().item());
        assertEquals(0L, one.minWithIndices(-1, true).indices().toLongArray()[0]);
        assertEquals(2.5f, one.sort().values().item());
        assertEquals(2.5f, one.topk(1).values().item());
        assertEquals(2.5f, one.cumsum(0).item());
        assertEquals(Shape.of(), one.cumprod(0).shape());
        assertEquals(2.5f, one.sum(new int[] {0}, false).item());
        assertEquals(2.5f, one.prod().item());
        assertThrows(IndexOutOfBoundsException.class, () -> one.sort(1, false));
    }

    @Test
    void smallestAndItsPlace() {
        assertEquals(1, X.argmin());
        assertArrayEquals(new int[] {1, 2}, X.argmin(1));
        assertEquals(1f, X.min().item());
        assertArrayEquals(new float[] {1, 4}, X.min(1).data());
        assertArrayEquals(new float[] {3, 1, 2}, X.min(0, false).data());
        assertArrayEquals(new long[] {1, 2, 0, 2, 1, 0}, X.argsort(1, false).toLongArray());
    }

    @Test
    void emptyAndDegenerateRows() {
        assertEquals(Shape.of(2), Torch.zeros(2, 0).sum(new int[] {1}, false).shape());
        assertEquals(1f, Torch.zeros(2, 0).prod(1, false).toFloatArray()[0], "an empty product is 1");
        assertTrue(Float.isNaN(Torch.tensor(1f).var().item()), "one number has no spread with correction 1");
        assertEquals(0f, Torch.tensor(1f).var(new int[0], 0, false).item());
        assertEquals(Shape.of(2, 0), Torch.zeros(2, 0).sort(1, false).values().shape());
        assertEquals(DType.BOOL, Torch.zeros(2, 0).all(1, false).dtype());
        assertArrayEquals(new boolean[] {true, true}, Torch.zeros(2, 0).all(1, false).toBooleanArray());
    }
}
