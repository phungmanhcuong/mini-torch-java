package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

/**
 * Hooks, retained gradients, leaves and switching gradients on and off. The expected numbers are what PyTorch 2.15
 * gives for the same lines (noted next to each).
 */
class AutogradHooksTest {
    @Test
    void aHookChangesTheGradientAndRetainGradKeepsItAfterTheHooks() {
        for (DType kind : new DType[] {DType.FLOAT32, DType.FLOAT64}) {
            Tensor x = Torch.tensor(new double[] {1, 2, 3}).to(kind).requiresGrad(true);
            Tensor y = x.mul(2.0).retainGrad();
            RemovableHandle handle = y.registerHook(g -> g.mul(3.0));
            Tensor z = y.mul(y).sum();
            z.backward();
            // PyTorch: x.grad [24, 48, 72], y.grad [12, 24, 36]
            assertArrayEquals(new double[] {24, 48, 72}, x.grad().toDoubleArray());
            assertArrayEquals(new double[] {12, 24, 36}, y.grad().toDoubleArray());
            assertTrue(x.isLeaf());
            assertFalse(y.isLeaf());
            assertTrue(y.retainsGrad());
            z.backward();  // PyTorch: both add up: [48, 96, 144], [24, 48, 72]
            assertArrayEquals(new double[] {48, 96, 144}, x.grad().toDoubleArray());
            assertArrayEquals(new double[] {24, 48, 72}, y.grad().toDoubleArray());
            x.zeroGrad();
            y.zeroGrad();
            handle.remove();
            y.mul(y).sum().backward();  // without the hook: 2 * 2y and 2y
            assertArrayEquals(new double[] {8, 16, 24}, x.grad().toDoubleArray());
            assertArrayEquals(new double[] {4, 8, 12}, y.grad().toDoubleArray());
            assertTrue(kind == x.grad().dtype());
        }
    }

    @Test
    void hooksRunInOrderOnLeavesAndInAutogradGrad() {
        Tensor w = Torch.tensor(1f, 1f).requiresGrad(true);
        w.registerHook(g -> g.add(1.0));
        w.mul(5.0).sum().backward();
        assertArrayEquals(new float[] {6, 6}, w.grad().data(), "PyTorch: [6, 6]: the hook runs before .grad");

        List<double[]> seen = new ArrayList<>();
        Tensor a = Torch.tensor(new double[] {1, 2}).requiresGrad(true);
        Tensor b = a.mul(3.0);
        b.registerHook(g -> {
            seen.add(g.toDoubleArray());
            return null;  // keeps the gradient
        });
        b.registerHook(g -> g.mul(10.0));
        b.sum().backward();
        assertArrayEquals(new double[] {1, 1}, seen.get(0), "PyTorch: the first hook sees [1, 1]");
        assertArrayEquals(new double[] {30, 30}, a.grad().toDoubleArray(), "PyTorch: [30, 30]");
        Tensor[] found = Autograd.grad(b.mul(b).sum(), a);
        assertArrayEquals(new double[] {180, 360}, found[0].toDoubleArray(), "PyTorch: [180, 360]");
        assertArrayEquals(new double[] {30, 30}, a.grad().toDoubleArray(), "autograd.grad leaves .grad alone");
        assertArrayEquals(new double[] {6, 12}, seen.get(1), "hooks run in autograd.grad too: 2b");
    }

    @Test
    void whatPyTorchRefusesIsRefused() {
        Tensor plain = Torch.tensor(1f, 2f);
        assertThrows(IllegalStateException.class, () -> plain.registerHook(g -> g));
        assertThrows(IllegalStateException.class, plain::retainGrad);
        Tensor x = Torch.tensor(1f, 2f).requiresGrad(true);
        Tensor y = x.mul(2.0);
        y.registerHook(g -> Torch.zeros(3));
        assertThrows(IllegalStateException.class, () -> y.sum().backward(), "a hook must keep the shape");
        assertNull(x.grad());
        assertFalse(x.retainGrad().retainsGrad(), "a leaf keeps its gradient anyway");
    }

    @Test
    void gradientsSwitchOnAndOffAndNest() {
        Tensor a = Torch.tensor(1f, 2f).requiresGrad(true);
        assertTrue(Torch.isGradEnabled());
        try (Tensor.NoGrad off = Torch.noGrad()) {
            try (GradMode on = Torch.enableGrad()) {
                assertTrue(a.mul(2.0).requiresGrad(), "PyTorch: enable_grad inside no_grad records again");
                assertTrue(Torch.isGradEnabled());
            }
            assertFalse(Torch.isGradEnabled(), "closing puts back what was there");
            assertFalse(a.mul(2.0).requiresGrad());
        }
        GradMode mode = Torch.setGradEnabled(false);
        assertFalse(a.mul(2.0).requiresGrad(), "PyTorch: set_grad_enabled(False)");
        mode.close();
        assertTrue(Torch.isGradEnabled());
        try (GradMode off = Torch.setGradEnabled(false)) {
            try (GradMode stillOff = Torch.setGradEnabled(false)) {
                assertFalse(Torch.isGradEnabled());
            }
            assertFalse(Torch.isGradEnabled());
        }
        assertTrue(Torch.tensor(1f).isLeaf());
        assertTrue(Torch.tensor(1f).mul(2.0).isLeaf(), "PyTorch: made without a gradient, so a leaf");
        assertTrue(a.mul(2.0).detach().isLeaf());
    }
}
