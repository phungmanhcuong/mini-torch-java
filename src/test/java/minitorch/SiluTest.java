package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * silu and its gradient against the same formulas in 64-bit numbers, for every length up to a few vectors, for very
 * big and very small numbers, and for a table long enough to be split between threads. It runs with and without the
 * vector module (the build runs every test both ways).
 */
class SiluTest {
    private static double sigmoid(double x) {
        return x >= 0 ? 1.0 / (1.0 + Math.exp(-x)) : Math.exp(x) / (1.0 + Math.exp(x));
    }

    private static void check(float[] numbers, String what) {
        Tensor x = Torch.tensor(numbers.clone()).requiresGrad(true);
        Tensor y = x.silu();
        float[] g = new float[numbers.length];
        for (int i = 0; i < g.length; i++) {
            g[i] = 0.5f + (i % 7) * 0.25f;
        }
        y.backward(Torch.tensor(g));
        float[] out = y.data();
        float[] back = x.grad().data();
        for (int i = 0; i < numbers.length; i++) {
            double v = numbers[i];
            double s = sigmoid(v);
            double exact = v * s;
            double slope = g[i] * (s + v * s * (1.0 - s));
            assertEquals(exact, out[i], 1e-6 * Math.abs(exact) + 1e-30, what + ": silu of " + v);
            double size = g[i] * (s + Math.abs(v * s * (1.0 - s)));  // the slope is a difference near x = -1.28
            assertEquals(slope, back[i], 1e-6 * size + 1e-30,
                         what + ": gradient of silu at " + v);
        }
    }

    @Test
    void everyLengthAroundAVector() {
        Random random = new Random(3);
        for (int n = 1; n <= 37; n++) {
            float[] numbers = new float[n];
            for (int i = 0; i < n; i++) {
                numbers[i] = (float) (random.nextGaussian() * 4);
            }
            check(numbers, "length " + n);
        }
    }

    @Test
    void bigAndSmallNumbers() {
        check(new float[] {-100f, -88f, -87f, -30f, -5f, -1e-3f, -0f, 0f, 1e-3f, 5f, 30f, 87f, 88f, 100f, 1e30f, -1e30f},
              "big and small");
        float[] edges = Torch.tensor(Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, -0f).silu().data();
        assertEquals(Float.POSITIVE_INFINITY, edges[0]);
        assertTrue(Float.isNaN(edges[1]), "-inf * sigmoid(-inf) is -inf * 0, a NaN, as in PyTorch");
        assertTrue(Float.isNaN(edges[2]), "a NaN stays a NaN");
        assertEquals(0f, Math.abs(edges[3]));
    }

    @Test
    void theSameNumbersWithAnyNumberOfThreads() {
        int before = Threads.count();
        Random random = new Random(9);
        float[] numbers = new float[3 * Threads.PIECE + 5];  // several pieces, none of them a whole number of vectors
        for (int i = 0; i < numbers.length; i++) {
            numbers[i] = (float) (random.nextGaussian() * 6);
        }
        try {
            Threads.use(1);
            Tensor one = Torch.tensor(numbers.clone()).requiresGrad(true);
            Tensor yOne = one.silu();
            yOne.sum().backward();
            Threads.use(3);
            Tensor three = Torch.tensor(numbers.clone()).requiresGrad(true);
            Tensor yThree = three.silu();
            yThree.sum().backward();
            assertArrayEquals(yOne.data(), yThree.data());
            assertArrayEquals(one.grad().data(), three.grad().data());
        } finally {
            Threads.use(before);
        }
    }
}
