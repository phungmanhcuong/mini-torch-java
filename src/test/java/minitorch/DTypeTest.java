package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

import org.junit.jupiter.api.Test;

/** The kinds of number a tensor can hold: how they are made, read, mixed and refused. */
class DTypeTest {
    private static final Tensor WHOLE = Torch.tensor(new long[] {1, -2, 3});
    private static final Tensor FLAGS = Torch.tensor(new boolean[] {true, false, true});
    private static final Tensor DOUBLES = Torch.tensor(new double[] {1.5, -2.5, 3.0});

    @Test
    void theBiggerKindWins() {
        assertEquals(DType.INT64, DType.BOOL.promote(DType.INT64));
        assertEquals(DType.FLOAT32, DType.FLOAT32.promote(DType.INT64));
        assertEquals(DType.FLOAT64, DType.FLOAT32.promote(DType.FLOAT64));
        assertEquals(DType.FLOAT32, DType.INT64.orFloat());
        assertEquals(DType.FLOAT64, DType.FLOAT64.orFloat());
        assertEquals(DType.INT64, DType.BOOL.orInt());
        assertEquals(DType.FLOAT32, DType.FLOAT32.orInt());
        assertTrue(DType.FLOAT64.isFloatingPoint());
        assertFalse(DType.INT64.isFloatingPoint());
    }

    @Test
    void aNumberIsCutToFitItsKind() {
        assertEquals(1.0, DType.BOOL.cast(-0.5));
        assertEquals(1.0, DType.BOOL.cast(Double.NaN));  // PyTorch: torch.tensor(float('nan')).bool() is True
        assertEquals(0.0, DType.BOOL.cast(-0.0));
        assertEquals(-2.0, DType.INT64.cast(-2.9));  // toward 0, as in PyTorch
        assertEquals(0.0, DType.INT64.cast(Double.NaN));
        assertEquals((double) 0.1f, DType.FLOAT32.cast(0.1));
        assertEquals(0.1, DType.FLOAT64.cast(0.1));
    }

    @Test
    void tensorsAreMadeInEachKind() {
        assertEquals(DType.FLOAT32, Torch.tensor(1f, 2f).dtype());
        assertEquals(DType.FLOAT64, DOUBLES.dtype());
        assertEquals(DType.INT64, WHOLE.dtype());
        assertEquals(DType.INT64, Torch.tensor(new int[] {1, 2, 3, 4}, 2, 2).dtype());
        assertEquals(DType.BOOL, FLAGS.dtype());
        assertEquals(Shape.of(3), WHOLE.shape());
        assertEquals(Shape.of(2, 2), Torch.tensor(new double[] {1, 2, 3, 4}, 2, 2).shape());
        assertEquals(Shape.of(), Torch.scalar(2.9, DType.INT64).shape());
        assertEquals(2.0, Torch.scalar(2.9, DType.INT64).itemDouble());
        assertEquals(3, WHOLE.numel());
        assertThrows(IllegalArgumentException.class, () -> Torch.tensor(new double[] {1, 2, 3}, 2, 2));
    }

    @Test
    void theNumbersCanBeReadAsAnyJavaArray() {
        assertArrayEquals(new double[] {1.5, -2.5, 3.0}, DOUBLES.toDoubleArray());
        assertArrayEquals(new float[] {1.5f, -2.5f, 3f}, DOUBLES.toFloatArray());
        assertArrayEquals(new long[] {1, -2, 3}, DOUBLES.toLongArray());
        assertArrayEquals(new int[] {1, -2, 3}, WHOLE.toIntArray());
        assertArrayEquals(new boolean[] {true, false, true}, FLAGS.toBooleanArray());
        Tensor narrow = Torch.tensor(0f, 2.5f);
        assertArrayEquals(new double[] {0.0, 2.5}, narrow.toDoubleArray());
        assertArrayEquals(new float[] {0f, 2.5f}, narrow.toFloatArray());
        assertArrayEquals(new long[] {0, 2}, narrow.toLongArray());
        assertArrayEquals(new int[] {0, 2}, narrow.toIntArray());
        assertArrayEquals(new boolean[] {false, true}, narrow.toBooleanArray());
        double[] copy = DOUBLES.toDoubleArray();
        copy[0] = 99;
        assertEquals(1.5, DOUBLES.toDoubleArray()[0], "toDoubleArray gives a copy");
    }

    @Test
    void dataIsTheArrayOfA32BitTensorOnly() {
        IllegalStateException refused = assertThrows(IllegalStateException.class, DOUBLES::data);
        assertTrue(refused.getMessage().contains("toDoubleArray"));
        assertThrows(IllegalStateException.class, WHOLE::data);
    }

    @Test
    void toTheSameKindIsTheSameTensor() {
        assertSame(DOUBLES, DOUBLES.to(DType.FLOAT64));
        Tensor narrow = Torch.tensor(1f);
        assertSame(narrow, narrow.to(DType.FLOAT32));
        assertEquals(DType.FLOAT32, DOUBLES.to(DType.FLOAT32).dtype());
    }

    @Test
    void onlyFloatingPointTensorsWantGradients() {
        assertThrows(IllegalStateException.class, () -> Torch.tensor(new long[] {1}).requiresGrad(true));
        assertThrows(IllegalStateException.class, () -> Torch.tensor(new boolean[] {true}).requiresGrad(true));
        assertFalse(Torch.tensor(new long[] {1}).requiresGrad(false).requiresGrad());
        Tensor x = Torch.tensor(new double[] {1.5, 2.5}).requiresGrad(true);
        assertFalse(x.to(DType.INT64).requiresGrad(), "whole numbers carry no gradient");
        assertFalse(x.mul(2).detach().requiresGrad());
        assertEquals(DType.FLOAT64, x.detach().dtype());
    }

    @Test
    void aGradientCrossesFrom32To64BitsAndBack() {
        Tensor x = Torch.tensor(1.5f, 2.5f).requiresGrad(true);
        Tensor wide = x.to(DType.FLOAT64);
        wide.mul(wide).sum().backward();
        assertEquals(DType.FLOAT32, x.grad().dtype());
        assertArrayEquals(new float[] {3f, 5f}, x.grad().data());
        wide.mul(wide).sum().backward();
        assertArrayEquals(new float[] {6f, 10f}, x.grad().data(), "a second backward adds up");

        Tensor d = Torch.tensor(new double[] {1.5, 2.5}).requiresGrad(true);
        d.add(d).sum().backward();  // the same gradient array reaches d twice
        d.mul(3).backward(Torch.tensor(1f, 10f));  // a gradient of another kind is taken as this tensor's kind
        assertEquals(DType.FLOAT64, d.grad().dtype());
        assertArrayEquals(new double[] {5.0, 32.0}, d.grad().toDoubleArray());
        d.zeroGrad();
        assertNull(d.grad());
    }

    @Test
    void twoWeightsThatGetTheSameGradientKeepSeparateArrays() {
        Tensor a = Torch.tensor(new double[] {1.0}).requiresGrad(true);
        Tensor b = Torch.tensor(new double[] {2.0}).requiresGrad(true);
        a.add(b).sum().backward();
        a.add(b).sum().backward();
        assertArrayEquals(new double[] {2.0}, a.grad().toDoubleArray());
        assertArrayEquals(new double[] {2.0}, b.grad().toDoubleArray());
    }

    @Test
    void whatPyTorchRefusesIsRefused() {
        assertThrows(IllegalArgumentException.class, () -> FLAGS.sub(FLAGS));  // PyTorch: use logical_xor
        assertThrows(IllegalArgumentException.class, () -> WHOLE.sub(FLAGS));
        assertThrows(IllegalArgumentException.class, () -> FLAGS.sub(1));
        assertThrows(IllegalArgumentException.class, FLAGS::neg);
        assertThrows(IllegalArgumentException.class, FLAGS::abs);
        assertThrows(IllegalArgumentException.class, FLAGS::relu);
        assertThrows(IllegalArgumentException.class, WHOLE::silu);
        assertThrows(IllegalArgumentException.class, () -> WHOLE.pow(-1));  // PyTorch: Integers to negative integer powers
        assertThrows(IllegalStateException.class, WHOLE::mean);
        assertThrows(IllegalStateException.class, () -> FLAGS.mean(0));
        assertThrows(IllegalArgumentException.class, () -> WHOLE.softmax(0));
        assertThrows(IllegalArgumentException.class, () -> WHOLE.logSoftmax(0));
        Tensor table = Torch.tensor(new double[] {1, 2, 3, 4}, 2, 2);
        assertThrows(IllegalArgumentException.class, () -> table.matmul(Torch.tensor(new float[] {1, 2, 3, 4}, 2, 2)),
                     "PyTorch: expected both to have the same dtype");
        Tensor flags = Torch.tensor(new boolean[] {true, false, true, true}, 2, 2);
        assertThrows(IllegalArgumentException.class, () -> flags.matmul(flags));
        assertThrows(IllegalArgumentException.class, () -> table.matmul(Torch.tensor(new double[] {1, 2, 3})));
        assertThrows(IllegalStateException.class, () -> Torch.tensor(new double[0]).max());
        assertThrows(IllegalStateException.class, () -> Torch.tensor(new double[0], 2, 0).max(1));
        assertThrows(IllegalArgumentException.class,
                     () -> Broadcast.sources(Shape.of(2, 3), Shape.of(3)), "more axes than the target");
        assertThrows(IllegalArgumentException.class, () -> Broadcast.sources(Shape.of(2), Shape.of(3)));
    }

    @Test
    void theBiggestNumberTreatsANaNAsInPyTorch() {
        Tensor x = Torch.tensor(new double[] {1.0, Double.NaN, 3.0, Double.NaN}).requiresGrad(true);
        Tensor top = x.max();
        assertTrue(Double.isNaN(top.itemDouble()));
        top.backward();
        assertArrayEquals(new double[] {0.0, 0.5, 0.0, 0.5}, x.grad().toDoubleArray());
        assertEquals(1, Torch.tensor(new double[] {1.0, Double.NaN, 3.0}).argmax());
        assertArrayEquals(new int[] {2}, Torch.tensor(new long[] {1, 2, 7}, 1, 3).argmax(1));
    }

    @Test
    void itemReadsAnyKind() {
        assertEquals(1f, Torch.scalar(1, DType.BOOL).item());
        assertEquals(7.0, Torch.scalar(7, DType.INT64).itemDouble());
        assertThrows(IllegalStateException.class, WHOLE::itemDouble);
    }

    @Test
    void aTensorPrintsItsKind() {
        assertEquals("tensor(shape=(3), dtype=INT64, [1, -2, 3])", WHOLE.toString());
        assertEquals("tensor(shape=(3), dtype=BOOL, [true, false, true])", FLAGS.toString());
        assertEquals("tensor(shape=(3), dtype=FLOAT64, [1.5, -2.5, 3.0])", DOUBLES.toString());
        assertEquals("tensor(shape=(2), [1.0, 2.0])", Torch.tensor(1f, 2f).toString());
        assertTrue(Torch.tensor(new long[9]).toString().endsWith(", ...])"));
    }

    @Test
    void operationsOnTheWideKindsKeepNoHistoryInsideNoGrad() {
        Tensor x = Torch.tensor(new double[] {1.5, 2.5}).requiresGrad(true);
        try (Tensor.NoGrad off = Torch.noGrad()) {
            assertFalse(x.mul(2).requiresGrad());
        }
        assertTrue(x.mul(2).requiresGrad());
        assertThrows(IllegalStateException.class, () -> x.mul(2).requiresGrad(false));
        assertTrue(x.mul(2).requiresGrad(true).requiresGrad());
    }

    @Test
    void yourOwnOperationCanBeWrittenOnAnyKind() {
        Tensor x = Torch.tensor(new double[] {1.5, 2.5}).requiresGrad(true);
        Tensor twice = Tensor.result(new double[] {3.0, 5.0}, DType.FLOAT64, x.shape(), new Tensor[] {x},
            g -> new double[][] {{2 * g[0], 2 * g[1]}});
        twice.sum().backward();
        assertArrayEquals(new double[] {2.0, 2.0}, x.grad().toDoubleArray());
        Tensor whole = Tensor.result(new double[] {3.7, -5.2}, DType.INT64, x.shape(), new Tensor[] {x}, g -> null);
        assertArrayEquals(new long[] {3, -5}, whole.toLongArray());
        assertFalse(whole.requiresGrad());
    }

    @Test
    void catOfMixedKindsSendsEachPartItsGradient() {
        Tensor a = Torch.tensor(1f, 2f).requiresGrad(true);
        Tensor b = Torch.tensor(new double[] {3.0}).requiresGrad(true);
        Tensor joined = Torch.cat(List.of(a, b, Torch.tensor(new long[] {4})));
        assertEquals(DType.FLOAT64, joined.dtype());
        joined.mul(Torch.tensor(new double[] {1, 10, 100, 1000})).sum().backward();
        assertArrayEquals(new float[] {1f, 10f}, a.grad().data());
        assertArrayEquals(new double[] {100.0}, b.grad().toDoubleArray());
    }
}
