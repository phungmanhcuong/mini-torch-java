package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** Versions, sharing and what an in-place operation refuses, as PyTorch does. */
class InPlaceTest {
    @Test
    void aLeafThatWantsAGradientChangesOnlyWithoutGradients() {
        Tensor w = Torch.tensor(1f, 2f).requiresGrad(true);
        assertThrows(IllegalStateException.class, () -> w.add_(1.0));
        try (Tensor.NoGrad off = Torch.noGrad()) {
            assertSame(w, w.mul_(3.0));
        }
        assertArrayEquals(new float[] {3, 6}, w.data());
        assertEquals(1, w.version());
        assertTrue(w.isLeaf(), "still a leaf");
    }

    @Test
    void aChangedInputOfABackwardStepIsRefused() {
        Tensor w = Torch.tensor(1f, 2f).requiresGrad(true);
        Tensor loss = w.mul(w).sum();
        try (Tensor.NoGrad off = Torch.noGrad()) {
            w.sub_(0.5);  // as an optimizer would, but before backward()
        }
        IllegalStateException refused = assertThrows(IllegalStateException.class, loss::backward);
        assertTrue(refused.getMessage().contains("in-place"));
        Tensor x = Torch.tensor(new double[] {0.5, 1.5}).requiresGrad(true);
        Tensor y = x.exp();
        y.add_(1.0);  // exp's backward step reads its own result, as in PyTorch
        assertThrows(IllegalStateException.class, () -> y.sum().backward());
    }

    @Test
    void tensorsSharingNumbersSeeTheChangeAndShareTheVersion() {
        Tensor x = Torch.tensor(new float[] {1, 2, 3, 4}, 2, 2);
        Tensor flat = x.reshape(4);
        Tensor alias = x.detach();
        flat.add_(1.0);
        assertArrayEquals(new float[] {2, 3, 4, 5}, x.data());
        assertArrayEquals(new float[] {2, 3, 4, 5}, alias.data());
        assertEquals(1, x.version());
        assertEquals(1, alias.version());
        Tensor a = Torch.tensor(1f, 2f).requiresGrad(true);
        Tensor viewed = a.mul(2.0).reshape(2, 1);
        viewed.add_(1.0);  // a view of a result: refused at backward() rather than a wrong gradient
        assertThrows(IllegalStateException.class, () -> viewed.sum().backward());
    }

    @Test
    void whatPyTorchRefusesIsRefused() {
        Tensor whole = Torch.tensor(new long[] {1, 2});
        assertThrows(IllegalArgumentException.class, () -> whole.add_(1.5), "a FLOAT32 result into INT64");
        assertThrows(IllegalArgumentException.class, () -> Torch.tensor(new boolean[] {true}).add_(Torch.tensor(
            new long[] {1})), "INT64 into BOOL");
        assertThrows(IllegalArgumentException.class, () -> Torch.zeros(3).add_(Torch.zeros(2, 3)), "a bigger shape");
        assertArrayEquals(new long[] {3, 4}, whole.add_(2).toLongArray());
        Tensor buffer = Torch.zeros(2);
        Tensor w = Torch.tensor(1f, 2f).requiresGrad(true);
        buffer.add_(w);
        assertTrue(buffer.requiresGrad() && !buffer.isLeaf(), "a buffer that took in w now has history");
        buffer.mul_(w).sum().backward();
        assertArrayEquals(new float[] {2, 4}, w.grad().data(), "d(w * w)/dw = 2w");
    }

    @Test
    void anInPlaceResultCanChangeAgainWithoutHarm() {
        Tensor x = Torch.tensor(new double[] {0.5, -1.0}).requiresGrad(true);
        Tensor y = x.clone().exp_();
        y.mul_(3.0);  // PyTorch refuses this one (exp_ keeps its result); here exp_ kept a copy, so it is exact
        y.sum().backward();
        assertArrayEquals(new double[] {3 * Math.exp(0.5), 3 * Math.exp(-1.0)}, x.grad().toDoubleArray(), 1e-12);
    }
}
