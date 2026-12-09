package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/** Python's x[...] = v as PyTorch's functions, against real PyTorch: fixtures/tensor/assign.json. */
class AssignFixturesTest {
    private static final Fixtures.Cases CASES = new Fixtures.Cases();

    private static Tensor index(long... places) {
        return Torch.tensor(places);
    }

    static {
        CASES.two("slice_scatter", (a, b) -> a.sliceScatter(b, 1, 1, 5, 2));
        CASES.two("slice_scatter_dim0", (a, b) -> a.sliceScatter(b, 0, -2, Integer.MAX_VALUE, 1));
        CASES.two("select_scatter", (a, b) -> a.selectScatter(b, 1, -1));
        CASES.two("index_copy", (a, b) -> a.indexCopy(0, index(2, 0), b));
        CASES.two("index_add", (a, b) -> a.indexAdd(1, index(1, 1, 0), b));
        CASES.one("index_fill", a -> a.indexFill(1, index(0, 2), -1.5));
        CASES.one("int64_index_fill", a -> a.indexFill(0, index(1), 7));
        CASES.two("python_assignment", (a, b) -> a.sliceScatter(b, 1, 1, 3, 1));
        CASES.two("index_inplace", (a, b) -> a.clone().indexCopy_(1, index(3, 0), b)
            .indexAdd_(0, index(1, 1), Torch.ones(new int[] {2, 4}, a.dtype()).mul(0.5))
            .indexFill_(1, index(2), 9.0));
    }

    @TestFactory
    List<DynamicTest> everyCaseGivesWhatPyTorchGives() {
        return Fixtures.tests("tensor/assign.json", CASES);
    }

    @Test
    void aNumberOrASmallerSourceBroadcastsAndKindsMustMatch() {
        Tensor x = Torch.zeros(2, 3);
        assertArrayEquals(new float[] {0, 5, 0, 0, 5, 0}, x.selectScatter(Torch.scalar(5f), 1, 1).data(),
                          "Python's x[:, 1] = 5");
        assertThrows(IllegalArgumentException.class, () -> x.sliceScatter(Torch.zeros(new int[] {2, 1}, DType.INT64),
                                                                          1, 0, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> x.sliceScatter(Torch.zeros(3, 3), 1, 0, 1, 1));
    }
}
