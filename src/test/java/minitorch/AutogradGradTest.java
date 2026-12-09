package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

/** torch.autograd.grad and torch.autograd.gradcheck. */
class AutogradGradTest {
    private static Tensor doubles(double... values) {
        return Torch.tensor(values).requiresGrad(true);
    }

    @Test
    void gradGivesTheGradientsAndLeavesDotGradAlone() {
        Tensor x = doubles(1.0, 2.0, 3.0);
        Tensor w = Torch.tensor(2f, 3f, 4f).requiresGrad(true);
        Tensor middle = x.mul(x);
        Tensor loss = middle.mul(w).sum();
        Tensor[] found = Autograd.grad(loss, x, w, middle);  // PyTorch: torch.autograd.grad(loss, [x, w, middle])
        assertArrayEquals(new double[] {4.0, 12.0, 24.0}, found[0].toDoubleArray());
        assertArrayEquals(new float[] {1f, 4f, 9f}, found[1].data());
        assertEquals(DType.FLOAT32, found[1].dtype());
        assertArrayEquals(new double[] {2.0, 3.0, 4.0}, found[2].toDoubleArray(), "a tensor in the middle can be asked");
        assertNull(x.grad());
        assertNull(w.grad());
    }

    @Test
    void gradTakesAGradientToStartFrom() {
        Tensor x = doubles(1.0, 2.0);
        Tensor y = x.mul(3);
        Tensor[] found = Autograd.grad(y, new Tensor[] {x}, Torch.tensor(new double[] {1.0, 10.0}), false);
        assertArrayEquals(new double[] {3.0, 30.0}, found[0].toDoubleArray());
        assertThrows(IllegalStateException.class, () -> Autograd.grad(y, x), "more than one number needs a start");
        assertThrows(IllegalArgumentException.class,
                     () -> Autograd.grad(y, new Tensor[] {x}, Torch.tensor(new double[] {1.0}), false));
    }

    @Test
    void anInputThatWasNotUsedIsRefusedOrNull() {
        Tensor x = doubles(1.0);
        Tensor other = doubles(5.0);
        Tensor loss = x.mul(2).sum();
        assertThrows(IllegalStateException.class, () -> Autograd.grad(loss, x, other));
        Tensor[] found = Autograd.grad(loss, new Tensor[] {x, other}, null, true);
        assertArrayEquals(new double[] {2.0}, found[0].toDoubleArray());
        assertNull(found[1]);
        assertThrows(IllegalArgumentException.class, () -> Autograd.grad(loss, Torch.tensor(1f)),
                     "PyTorch: One of the differentiated Tensors does not require grad");
    }

    @Test
    void gradcheckPassesForARightGradient() {
        Tensor a = doubles(0.5, -1.5, 2.0);
        Tensor b = doubles(1.5, 0.5, -0.7);
        assertTrue(Autograd.gradcheck(in -> in[0].mul(in[1]).tanh().add(in[0].exp()), a, b));
        Tensor fixed = Torch.tensor(new double[] {1.0, 2.0, 3.0});  // wants no gradient: held still
        assertTrue(Autograd.gradcheck(in -> in[0].mul(in[1]), a, fixed));
        assertFalse(Autograd.gradcheck(in -> in[0].detach().mul(2), new Tensor[] {a}, 1e-6, 1e-5, 1e-3, false),
                    "a result cut off by detach() has no gradient, but a nudge still moves it");
    }

    @Test
    void gradcheckCatchesAWrongGradient() {
        Tensor x = doubles(0.5, -1.5);
        java.util.function.Function<Tensor[], Tensor> wrong = in -> Tensor.result(
            in[0].mul(in[0]).toDoubleArray(), DType.FLOAT64, in[0].shape(), new Tensor[] {in[0]},
            g -> new double[][] {g.clone()});  // the slope of x * x is 2x, not 1
        IllegalStateException caught = assertThrows(IllegalStateException.class, () -> Autograd.gradcheck(wrong, x));
        assertTrue(caught.getMessage().contains("a nudge says"), caught.getMessage());
        assertFalse(Autograd.gradcheck(wrong, new Tensor[] {x}, 1e-6, 1e-5, 1e-3, false));
    }

    @Test
    void gradcheckNeeds64BitInputs() {
        Tensor narrow = Torch.tensor(1f, 2f).requiresGrad(true);
        assertThrows(IllegalArgumentException.class, () -> Autograd.gradcheck(in -> in[0].mul(2), narrow));
    }
}
