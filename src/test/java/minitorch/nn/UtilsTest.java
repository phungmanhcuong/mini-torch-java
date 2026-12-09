package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.Test;

/** The helpers of torch.nn.utils that were added for parity; the values are what PyTorch 2.15 gives. */
class UtilsTest {
    @Test
    void clipGradValueCutsEachNumberOnItsOwn() {
        Parameter a = new Parameter(Torch.tensor(1f, 1f, 1f, 1f));
        Parameter untouched = new Parameter(Torch.tensor(1f));
        a.mul(Torch.tensor(3f, -4f, 0.5f, Float.NaN)).sum().backward();
        Utils.clipGradValue(List.of(a, untouched), 1.0);
        // PyTorch: clip_grad_value_ on the gradient [3, -4, 0.5, nan] gives [1, -1, 0.5, nan]
        assertEquals(1f, a.grad().data()[0]);
        assertEquals(-1f, a.grad().data()[1]);
        assertEquals(0.5f, a.grad().data()[2]);
        assertTrue(Float.isNaN(a.grad().data()[3]), "a NaN stays a NaN, as in PyTorch");
        assertNull(untouched.grad(), "a weight without a gradient is passed over");
    }

    @Test
    void theWeightsAsOneRowAndBack() {
        Parameter table = new Parameter(new float[] {1, 2, 3, 4}, 2, 2);
        Parameter row = new Parameter(new float[] {5, 6}, 2);
        List<Parameter> weights = List.of(table, row);
        Tensor vector = Utils.parametersToVector(weights);
        assertEquals(Shape.of(6), vector.shape());
        assertArrayEquals(new float[] {1, 2, 3, 4, 5, 6}, vector.data());
        vector.mul(Torch.tensor(1f, 2f, 3f, 4f, 5f, 6f)).sum().backward();
        assertArrayEquals(new float[] {1, 2, 3, 4}, table.grad().data(), "the gradient flows back to the weights");
        assertArrayEquals(new float[] {5, 6}, row.grad().data());

        Utils.vectorToParameters(Torch.tensor(9f, 8f, 7f, 6f, 5f, 4f), weights);
        assertArrayEquals(new float[] {9, 8, 7, 6}, table.data());
        assertArrayEquals(new float[] {5, 4}, row.data());
        Tensor tooShort = Torch.tensor(1f, 2f);
        assertThrows(IllegalArgumentException.class, () -> Utils.vectorToParameters(tooShort, weights));
        Tensor wrongShape = Torch.zeros(2, 3);
        assertThrows(IllegalArgumentException.class, () -> Utils.vectorToParameters(wrongShape, weights));
        List<Parameter> none = List.of();
        assertThrows(IllegalArgumentException.class, () -> Utils.parametersToVector(none));
    }
}
