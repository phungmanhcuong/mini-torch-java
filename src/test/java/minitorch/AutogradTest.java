package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Test;

/** How gradients behave around the operations: when they are kept, added up, switched off, or refused. */
class AutogradTest {
    private static Tensor leaf(float... data) {
        return Torch.tensor(data).requiresGrad(true);
    }

    @Test
    void aSecondBackwardAddsToTheGradientUntilItIsForgotten() {
        Tensor x = leaf(1f, 2f, 3f);
        x.mul(2f).sum().backward();
        assertArrayEquals(new float[] {2f, 2f, 2f}, x.grad().data());
        x.mul(2f).sum().backward();
        assertArrayEquals(new float[] {4f, 4f, 4f}, x.grad().data());
        x.zeroGrad();
        assertNull(x.grad());
    }

    @Test
    void onlyTensorsThatWereNotMadeByAnOperationKeepAGradient() {
        Tensor x = leaf(1f, 2f);
        Tensor middle = x.mul(3f);
        middle.sum().backward();
        assertNull(middle.grad());
        assertArrayEquals(new float[] {3f, 3f}, x.grad().data());
        Tensor plain = Torch.tensor(1f, 2f);
        x.add(plain).sum().backward();
        assertNull(plain.grad(), "a tensor that does not want a gradient gets none");
    }

    @Test
    void backwardNeedsOneNumberOrAGradientOfTheSameShape() {
        Tensor x = leaf(1f, 2f, 3f);
        Tensor y = x.mul(x);
        assertThrows(IllegalStateException.class, y::backward);
        y.backward(Torch.tensor(1f, 10f, 100f));
        assertArrayEquals(new float[] {2f, 40f, 600f}, x.grad().data());
        assertThrows(IllegalArgumentException.class, () -> y.backward(Torch.tensor(1f, 2f)));
        assertThrows(IllegalStateException.class, () -> Torch.tensor(1f).sum().backward(),
                     "nothing here wants a gradient");
    }

    @Test
    void noGradSwitchesGradientsOffAndBackOn() {
        Tensor x = leaf(1f, 2f);
        try (var off = Torch.noGrad()) {
            assertFalse(x.mul(2f).requiresGrad());
            try (var inner = Torch.noGrad()) {
                assertFalse(x.mul(2f).requiresGrad());
            }
            assertFalse(x.mul(2f).requiresGrad(), "closing the inner one must not switch gradients back on");
        }
        assertTrue(x.mul(2f).requiresGrad());
    }

    @Test
    void noGradInOneThreadLeavesOtherThreadsAlone() throws InterruptedException {
        Tensor x = leaf(1f, 2f);
        boolean[] elsewhere = new boolean[1];
        try (var off = Torch.noGrad()) {
            Thread other = new Thread(() -> elsewhere[0] = x.mul(2f).requiresGrad());
            other.start();
            other.join();
        }
        assertTrue(elsewhere[0]);
    }

    @Test
    void detachCutsTheWayBack() {
        Tensor x = leaf(1f, 2f);
        Tensor cut = x.mul(3f).detach();
        assertFalse(cut.requiresGrad());
        x.mul(cut).sum().backward();
        assertArrayEquals(new float[] {3f, 6f}, x.grad().data(), "the detached tensor counts as plain numbers");
    }

    @Test
    void aResultCannotBeToldToWantAGradient() {
        Tensor result = leaf(1f).mul(2f);
        assertThrows(IllegalStateException.class, () -> result.requiresGrad(false));
    }

    @Test
    void aLongChainOfOperationsDoesNotOverflowTheStack() {
        Tensor x = leaf(1f);
        Tensor y = x;
        for (int i = 0; i < 20_000; i++) {
            y = y.add(1f);
        }
        y.backward();
        assertArrayEquals(new float[] {1f}, x.grad().data());
    }

    @Test
    void theGradientIsACopyNotTheArrayThatWasPassedBack() {
        Tensor x = leaf(1f, 2f);
        Tensor start = Torch.tensor(5f, 7f);
        x.reshape(2).backward(start);
        assertNotSame(start.data(), x.grad().data());
        x.grad().data()[0] = 99f;
        assertEquals(5f, start.data()[0]);
    }

    @Test
    void shapesThatDoNotFitAreRefused() {
        Tensor a = Torch.zeros(2, 3);
        assertThrows(IllegalArgumentException.class, () -> a.add(Torch.zeros(4)));
        assertThrows(IllegalArgumentException.class, () -> a.matmul(Torch.zeros(2, 3)));
        assertThrows(IllegalArgumentException.class, () -> a.matmul(Tensor.scalar(2f)));
        assertThrows(IllegalArgumentException.class, () -> a.reshape(4, 2));
        assertThrows(IllegalArgumentException.class, () -> a.reshape(-1, -1));
        assertThrows(IllegalArgumentException.class, () -> Torch.zeros(0).reshape(-1, 0),
                     "PyTorch refuses it too: any size would do for the -1");
        assertThrows(IllegalArgumentException.class, () -> a.permute(0, 0));
        assertThrows(IllegalArgumentException.class, () -> a.permute(0));
        assertThrows(IndexOutOfBoundsException.class, () -> a.slice(1, 2, 4));
        assertThrows(IndexOutOfBoundsException.class, () -> a.slice(1, 2, 1));
        assertThrows(IndexOutOfBoundsException.class, () -> a.indexSelect(0, new int[] {2}));
        assertThrows(IndexOutOfBoundsException.class, () -> a.sum(2, false));
        assertThrows(IndexOutOfBoundsException.class, () -> a.unsqueeze(4));
        assertThrows(IllegalStateException.class, a::item);
        assertThrows(IllegalStateException.class, () -> Torch.zeros(2, 3, 4).t());
        assertThrows(IllegalArgumentException.class, () -> Torch.cat(List.of(a, Torch.zeros(2, 4)), 0));
        assertThrows(IllegalArgumentException.class, () -> Torch.cat(List.of(), 0));
        assertThrows(IllegalArgumentException.class, () -> new Tensor(new float[5], 2, 3));
        assertThrows(IllegalStateException.class, () -> Torch.zeros(0).max());
    }

    @Test
    void anEmptySliceAndAnEmptyTensorWork() {
        Tensor a = Torch.zeros(2, 3).requiresGrad(true);
        Tensor none = a.slice(1, 1, 1);
        assertEquals(Shape.of(2, 0), none.shape());
        none.sum().backward();
        assertArrayEquals(new float[6], a.grad().data());
        assertEquals(Shape.of(0, 4), Torch.zeros(0, 3).matmul(Torch.zeros(3, 4)).shape());
    }

    /**
     * What PyTorch 2.10 does with a NaN ("not a number"): relu keeps it; max() gives it; argmax gives its place.
     * A NaN that is silently turned into 0 would hide a calculation that went wrong.
     */
    @Test
    void aNanIsNotHidden() {
        Tensor x = Torch.tensor(-1f, 0f, Float.NaN, 2f);
        float[] relu = x.relu().data();
        assertEquals(0f, relu[0]);
        assertEquals(0f, relu[1]);
        assertTrue(Float.isNaN(relu[2]));
        assertEquals(2f, relu[3]);
        Tensor y = Torch.tensor(1f, Float.NaN, 3f);
        assertTrue(Float.isNaN(y.max().item()));
        assertEquals(1, y.argmax());
        assertTrue(Float.isNaN(y.max(0, false).item()));
        Tensor rows = Torch.tensor(new float[][] {{1f, Float.NaN, 3f}, {4f, 2f, 1f}});
        assertArrayEquals(new int[] {1, 0}, rows.argmax(1));
        assertTrue(Float.isNaN(rows.max(1, false).data()[0]));
        assertEquals(4f, rows.max(1, false).data()[1]);
    }

    /** PyTorch 2.10: relu(nan) has the gradient 1; [nan, 1].max() sends its gradient to the NaN: [1, 0]. */
    @Test
    void aNanKeepsItsGradient() {
        Tensor x = leaf(Float.NaN);
        x.relu().sum().backward();
        assertArrayEquals(new float[] {1f}, x.grad().data());
        Tensor y = leaf(Float.NaN, 1f);
        y.max().backward();
        assertArrayEquals(new float[] {1f, 0f}, y.grad().data());
    }

    /** PyTorch 2.10: in z = x * y, a y that is told to want a gradient after z was made gets none. */
    @Test
    void wantingAGradientCountsFromThenOn() {
        Tensor x = leaf(2f);
        Tensor y = Torch.tensor(3f);
        Tensor z = x.mul(y);
        y.requiresGrad(true);
        z.sum().backward();
        assertNull(y.grad());
        assertArrayEquals(new float[] {3f}, x.grad().data());
        Tensor result = x.mul(2);
        assertSame(result, result.requiresGrad(true), "already on: nothing changes, as in PyTorch");
        Tensor off = leaf(2f);
        Tensor made = off.mul(3);
        off.requiresGrad(false);
        made.backward();
        assertNull(off.grad(), "PyTorch 2.10: a leaf switched off before backward() keeps no gradient");
    }

    /** PyTorch 2.10: for a / b at a = b = 1e-25 the gradient of b is -1e25; at 1e20 it is -1e-20. */
    @Test
    void theGradientOfDividingDoesNotOverflowEarly() {
        for (float size : new float[] {1e-25f, 1e20f}) {
            Tensor b = leaf(size);
            Torch.tensor(size).div(b).backward();
            assertEquals(-1.0 / size, b.grad().item(), 1e-5 / size);
        }
        assertThrows(ArithmeticException.class, () -> Torch.zeros(0, 65536, 65536).flatten(1));
        assertEquals(Shape.of(0), Torch.zeros(100_000, 100_000, 0).flatten(0).shape(), "PyTorch 2.10: (0)");
    }

    /**
     * PyTorch 2.10, at x = 1e-39 (so small that 1 / x does not fit in 32 bits): log with the gradient 0 arriving
     * gives 0, with 1e-39 arriving gives 1; dividing 1 by 1e-39 with 1e-39 arriving gives 1.
     */
    @Test
    void gradientsAreDividedNotMultipliedByAnOverflowingInverse() {
        float tiny = 1e-39f;
        Tensor x = leaf(tiny);
        x.log().backward(Torch.tensor(0f));
        assertArrayEquals(new float[] {0f}, x.grad().data());
        x.zeroGrad();
        x.log().backward(Torch.tensor(tiny));
        assertEquals(1f, x.grad().item(), 1e-5f);
        Tensor a = leaf(1f);
        a.div(Torch.tensor(tiny)).backward(Torch.tensor(tiny));
        assertEquals(1f, a.grad().item(), 1e-5f);
        Tensor b = leaf(1f);
        b.div(tiny).backward(Torch.tensor(tiny));
        assertEquals(1f, b.grad().item(), 1e-5f);
        Tensor one = Tensor.scalar(1f);
        Tensor picked = one.indexSelect(0, new int[] {0});
        one.data()[0] = 9f;
        assertEquals(1f, picked.item(), "indexSelect copies, also for one number");
    }

    /** PyTorch 2.10: relu at -1 and x**0 give the gradient 0 even when an infinite gradient arrives. */
    @Test
    void aZeroSlopeStaysZeroUnderAnInfiniteGradient() {
        Tensor x = leaf(-1f, 1f);
        x.relu().backward(Torch.tensor(Float.POSITIVE_INFINITY, 1f));
        assertArrayEquals(new float[] {0f, 1f}, x.grad().data());
        Tensor p = leaf(2f);
        p.pow(0).backward(Torch.tensor(Float.POSITIVE_INFINITY));
        assertArrayEquals(new float[] {0f}, p.grad().data());
    }

    /** One number has the axes 0 and -1 only, as in PyTorch. */
    @Test
    void oneNumberHasOnlyTheAxesZeroAndMinusOne() {
        Tensor one = Tensor.scalar(5f);
        assertEquals(0, one.argmax(0)[0]);
        assertEquals(Shape.of(1), one.unsqueeze(0).shape());
        assertEquals(Shape.of(1), one.flatten(0).shape());
        assertThrows(IndexOutOfBoundsException.class, () -> one.flatten(2));
        assertThrows(IndexOutOfBoundsException.class, () -> one.sum(1));
        assertThrows(IndexOutOfBoundsException.class, () -> one.squeeze(1));
        assertThrows(IndexOutOfBoundsException.class, () -> one.softmax(-2));
        assertThrows(IndexOutOfBoundsException.class, () -> one.slice(0, 0, 1));
        assertEquals(Shape.of(), one.transpose(0, -1).shape());
        assertEquals(5f, one.indexSelect(0, new int[] {0}).item());
        assertThrows(IndexOutOfBoundsException.class, () -> one.indexSelect(0, new int[] {1}));
        assertThrows(IndexOutOfBoundsException.class, () -> one.transpose(0, 1));
        assertThrows(IllegalArgumentException.class, () -> Torch.arange(-3));
        assertEquals(0, Shape.of(1_000_000, 1_000_000, 1_000_000, 0).count(), "PyTorch allows this shape too");
        assertThrows(IllegalStateException.class, () -> Torch.zeros(2, 2, 2).t());
    }

    @Test
    void makingTensors() {
        float[] numbers = {1f, 2f, 3f, 4f};
        Tensor copied = Torch.tensor(numbers, 2, 2);
        numbers[0] = 9f;
        assertEquals(1f, copied.data()[0], "Torch.tensor copies the array");
        assertEquals(Shape.of(2, 2), Torch.tensor(new float[][] {{1, 2}, {3, 4}}).shape());
        assertThrows(IllegalArgumentException.class, () -> Torch.tensor(new float[][] {{1, 2}, {3}}));
        assertArrayEquals(new float[] {1f, 1f, 1f}, Torch.ones(3).data());
        assertArrayEquals(new float[] {7f, 7f}, Torch.full(new int[] {2}, 7.0).data());
        assertEquals(Shape.of(2, 3), Torch.full(new int[] {2, 3}, 5).shape(), "the shape first, as in PyTorch");
        assertEquals(Shape.of(), Torch.scalar(5).shape());
        assertEquals(Shape.of(4), Torch.cat(List.of(Torch.zeros(2), Torch.zeros(2))).shape());
        assertEquals(Shape.of(2, 2), Torch.stack(List.of(Torch.zeros(2), Torch.zeros(2))).shape());
        assertEquals(Shape.of(1), Torch.tensor(5f).shape());
        assertArrayEquals(new float[] {2.5f, 5f}, Torch.tensor(1f, 2f).mul(2.5).data(), "a plain decimal number");
        assertArrayEquals(new float[] {0f, 1f, 2f, 3f}, Torch.arange(4).data());
        assertEquals(3, Torch.zeros(2, 3).size(-1));
        assertEquals(2, Torch.zeros(2, 3).dim());
        assertEquals(6, Torch.zeros(2, 3).numel());
        assertEquals("tensor(shape=(2), [1.0, 2.0])", Torch.tensor(1f, 2f).toString());
    }

    @Test
    void theSameSeedGivesTheSameRandomNumbers() {
        Torch.manualSeed(7);
        float[] first = Torch.randn(2, 3).data();
        int[] order = Torch.randperm(10);
        Torch.manualSeed(7);
        assertArrayEquals(first, Torch.randn(2, 3).data());
        assertArrayEquals(order, Torch.randperm(10));
        int[] sorted = order.clone();
        Arrays.sort(sorted);
        assertArrayEquals(new int[] {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, sorted, "every number once");
        for (float value : Torch.rand(1000).data()) {
            assertTrue(value >= 0f && value < 1f);
        }
    }

    @Test
    void theNumberOfThreadsDoesNotChangeTheResult() {
        Torch.manualSeed(1);
        Tensor a = Torch.randn(70, 90);
        Tensor b = Torch.randn(90, 50);
        int before = Threads.count();
        try {
            Threads.use(1);
            float[] one = a.matmul(b).data();
            Threads.use(4);
            assertArrayEquals(one, a.matmul(b).data());
        } finally {
            Threads.use(before);
        }
    }
}
