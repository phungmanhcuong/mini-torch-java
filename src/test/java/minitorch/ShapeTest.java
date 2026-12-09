package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;

import org.junit.jupiter.api.Test;

/** The edges of moving, repeating, picking and placing: what is refused, and the corner cases. */
class ShapeTest {
    private static final Tensor X = Torch.tensor(new float[] {1, 2, 3, 4, 5, 6}, 2, 3);
    private static final Tensor INDEX = Torch.tensor(new long[] {0, 1, 0, 1, 0, 1}, 2, 3);

    @Test
    void whatPyTorchRefusesIsRefused() {
        assertThrows(IllegalArgumentException.class, () -> X.expand(3), "fewer axes");
        assertThrows(IllegalArgumentException.class, () -> X.expand(-1, 2, 3), "-1 for a new axis");
        assertThrows(IllegalArgumentException.class, () -> X.expand(2, 4), "only a size of 1 can grow");
        assertThrows(IllegalArgumentException.class, () -> X.repeat(2), "fewer counts than axes");
        assertThrows(IllegalArgumentException.class, () -> X.repeat(1, -1));
        assertThrows(IllegalArgumentException.class, () -> X.repeatInterleave(-1, 0));
        assertThrows(IllegalArgumentException.class, () -> X.flip(1, -1), "one axis twice");
        assertThrows(IllegalArgumentException.class, () -> X.roll(new int[] {1, 2}));
        assertThrows(IllegalArgumentException.class, () -> X.roll(new int[] {1, 2}, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> X.roll(1, 2));
        assertThrows(IllegalArgumentException.class, () -> X.slice(1, 0, 3, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> X.narrow(1, 2, 2));
        assertThrows(IndexOutOfBoundsException.class, () -> X.narrow(1, -4, 1));
        assertThrows(IndexOutOfBoundsException.class, () -> X.narrow(1, 0, -1));
        assertThrows(IndexOutOfBoundsException.class, () -> X.select(0, 2));
        assertThrows(IndexOutOfBoundsException.class, () -> X.select(0, -3));
        assertThrows(IllegalArgumentException.class, () -> X.split(0, 1));
        assertThrows(IllegalArgumentException.class, () -> X.split(new int[] {1, 1}, 1), "do not add up");
        assertThrows(IllegalArgumentException.class, () -> X.split(new int[] {4, -1}, 1));
        assertThrows(IllegalArgumentException.class, () -> X.chunk(0, 1));
        assertThrows(IllegalArgumentException.class, () -> X.flatten(1, 0));
        assertThrows(IllegalArgumentException.class, () -> X.unflatten(1, 2, 2));
        assertThrows(IllegalArgumentException.class, () -> X.unflatten(1));
        assertThrows(IllegalArgumentException.class, () -> X.gather(1, X), "a float index");
        assertThrows(IndexOutOfBoundsException.class, () -> X.gather(1, Torch.tensor(new long[] {3}, 1, 1)));
        assertThrows(IllegalArgumentException.class, () -> X.gather(1, Torch.tensor(new long[] {0})), "rank");
        assertThrows(IllegalArgumentException.class, () -> X.gather(1, Torch.tensor(new long[3], 3, 1)), "too big");
        assertThrows(IllegalArgumentException.class, () -> X.indexSelect(0, Torch.tensor(new long[] {0}, 1, 1)));
        assertThrows(IllegalArgumentException.class, () -> X.scatter(1, INDEX, INDEX), "src of another kind");
        assertThrows(IllegalArgumentException.class, () -> X.scatter(1, INDEX, Torch.zeros(1, 1)), "src too small");
        assertThrows(IllegalArgumentException.class, () -> X.maskedSelect(INDEX));
        assertThrows(IllegalArgumentException.class, () -> Torch.tensor(1f, 2f).tril());
        assertThrows(IllegalArgumentException.class, () -> X.diagonal(0, 1, -1));
        assertThrows(IllegalArgumentException.class, () -> Torch.zeros(2, 2, 2).diag(0));
    }

    @Test
    void negativeIndexNumbersCountFromTheEnd() {
        Tensor picked = X.gather(1, Torch.tensor(new long[] {-1, -3}, 2, 1));
        assertArrayEquals(new float[] {3, 4}, picked.data());
        assertArrayEquals(new float[] {4, 5, 6}, X.indexSelect(0, Torch.tensor(new long[] {-1})).data());
    }

    @Test
    void cornerCases() {
        assertEquals(Shape.of(1), Torch.scalar(5f).flatten(0, 0).shape(), "one number flattens to one axis");
        assertEquals(1, Torch.zeros(0, 2).split(3, 0).size(), "an empty axis gives one empty part");
        assertArrayEquals(new float[] {1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6}, X.tile(2).data(),
                          "fewer counts than axes: the axes in front get 1");
        assertEquals(Shape.of(2, 6), X.tile(2).shape());
        assertEquals(Shape.of(0, 3), X.repeat(0, 1).shape());
        assertEquals(Shape.of(0), X.diagonal(5, 0, 1).shape(), "a diagonal beyond the table is empty");
        assertEquals(Shape.of(2, 0), X.slice(1, 3, 1, 1).shape());
        List<Tensor> parts = X.unbind(0);
        assertArrayEquals(new float[] {4, 5, 6}, parts.get(1).data());
        assertEquals(DType.FLOAT32, X.expand(2, 2, 3).dtype());
        assertArrayEquals(new long[] {0, 1, 1, 0, 1, 2}, INDEX.nonzero().toLongArray(),
                          "the places of the three numbers that are not 0, row and column");
    }

    @Test
    void scatterWithAPlaceNamedTwiceKeepsTheLastAndAddingAddsBoth() {
        Tensor index = Torch.tensor(new long[] {1, 1}, 1, 2);
        Tensor src = Torch.tensor(new float[] {7, 9}, 1, 2);
        Tensor row = Torch.zeros(1, 3);
        assertArrayEquals(new float[] {0, 9, 0}, row.scatter(1, index, src).data());
        assertArrayEquals(new float[] {0, 16, 0}, row.scatterAdd(1, index, src).data());
    }
}
