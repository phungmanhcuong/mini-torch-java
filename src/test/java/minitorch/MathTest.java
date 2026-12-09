package minitorch;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** The edges of the math operations: what is refused, what is equal, and the error function far out. */
class MathTest {
    private static final Tensor WHOLE = Torch.tensor(new long[] {1, -2, 3});
    private static final Tensor FLAGS = Torch.tensor(new boolean[] {true, false, true});
    private static final Tensor NARROW = Torch.tensor(1.5f, -2.5f, 3f);
    private static final Tensor DOUBLES = Torch.tensor(new double[] {1.5, -2.5, 3.0});

    @Test
    void whatPyTorchRefusesIsRefused() {
        assertThrows(IllegalArgumentException.class, FLAGS::floor);
        assertThrows(IllegalArgumentException.class, FLAGS::ceil);
        assertThrows(IllegalArgumentException.class, FLAGS::round);
        assertThrows(IllegalArgumentException.class, FLAGS::trunc);
        assertThrows(IllegalArgumentException.class, WHOLE::frac);
        assertThrows(IllegalArgumentException.class, () -> FLAGS.pow(FLAGS));
        assertThrows(IllegalArgumentException.class, () -> WHOLE.lerp(WHOLE, 0.5));
        assertThrows(IllegalArgumentException.class, () -> NARROW.lerp(DOUBLES, 0.5));
        assertThrows(IllegalArgumentException.class, () -> NARROW.lerp(NARROW, DOUBLES));
        assertThrows(IllegalArgumentException.class, () -> NARROW.where(WHOLE, NARROW));
        assertThrows(IllegalArgumentException.class, () -> NARROW.maskedFill(WHOLE, 1.0));
        assertThrows(ArithmeticException.class, () -> WHOLE.fmod(Torch.tensor(new long[] {1, 0, 1})));
        assertThrows(ArithmeticException.class, () -> WHOLE.remainder(Torch.scalar(0, DType.INT64)));
        assertThrows(ArithmeticException.class, () -> WHOLE.floorDivide(Torch.scalar(0, DType.INT64)));
        assertThrows(IllegalArgumentException.class, () -> NARROW.allclose(DOUBLES), "PyTorch: Float did not match Double");
    }

    @Test
    void equalComparesShapeAndNumbersWhateverTheKind() {
        assertTrue(Torch.tensor(new long[] {1, 2}).equal(Torch.tensor(1f, 2f)));
        assertFalse(Torch.tensor(new long[] {1, 2}).equal(Torch.tensor(new long[] {1, 2}, 1, 2)), "another shape");
        assertFalse(Torch.tensor(1f, 2f).equal(Torch.tensor(1f, 3f)));
        assertFalse(Torch.tensor(Float.NaN).equal(Torch.tensor(Float.NaN)), "a NaN equals nothing, as in PyTorch");
    }

    @Test
    void allcloseSaysWhetherEveryPairIsClose() {
        Tensor a = Torch.tensor(new double[] {1.0, 2.0, Double.NaN});
        Tensor near = Torch.tensor(new double[] {1.0 + 1e-7, 2.0, Double.NaN});
        assertFalse(a.allclose(near), "a NaN is not close to a NaN unless asked");
        assertTrue(a.allclose(near, 1e-5, 1e-8, true));
        assertFalse(a.allclose(Torch.tensor(new double[] {1.1, 2.0, Double.NaN}), 1e-5, 1e-8, true));
        assertTrue(NARROW.allclose(NARROW));
    }

    @Test
    void theErrorFunctionHoldsFarOut() {
        assertEquals(1.0, MathOps.erf(30.0));
        assertEquals(-1.0, MathOps.erf(-30.0));
        assertEquals(0.0, MathOps.erfc(30.0));
        assertEquals(2.0, MathOps.erfc(-30.0));
        assertTrue(Double.isNaN(MathOps.erf(Double.NaN)));
        assertTrue(Double.isNaN(MathOps.erfc(Double.NaN)));
        assertEquals(0.0, MathOps.erf(0.0));
        // Python: math.erfc(10.0) is 2.088487583762545e-45
        assertEquals(2.088487583762545e-45, MathOps.erfc(10.0), 1e-57);
    }

    @Test
    void comparisonsCarryNoGradient() {
        Tensor x = Torch.tensor(new double[] {1.0, 2.0}).requiresGrad(true);
        assertFalse(x.gt(1.5).requiresGrad());
        assertFalse(x.eq(x).requiresGrad());
        assertFalse(x.floorDivide(x).requiresGrad(), "PyTorch has no gradient for floor_divide");
        assertTrue(x.floor().requiresGrad(), "floor has a gradient: 0");
    }
}
