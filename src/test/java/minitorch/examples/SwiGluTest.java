package minitorch.examples;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Random;
import minitorch.Tensor;
import minitorch.Threads;
import minitorch.Torch;
import org.junit.jupiter.api.Test;

/**
 * The one-pass gate against {@code gate.silu().mul(up)}: the same result and the same two gradients, bit for bit, for
 * every length up to a few vectors, for very big and very small numbers, infinities and NaN, and for a table long
 * enough to be split between threads. It runs with and without the vector module (the build runs every test both
 * ways).
 */
class SwiGluTest {
    /** Result, gradient of gate and gradient of up, from the one-pass gate or from the written-out one. */
    private static float[][] run(float[] gate, float[] up, float[] g, boolean fused) {
        Tensor a = Torch.tensor(gate).requiresGrad(true);
        Tensor b = Torch.tensor(up).requiresGrad(true);
        Tensor y = fused ? SwiGlu.apply(a, b) : a.silu().mul(b);
        y.backward(Torch.tensor(g));
        return new float[][] {y.data(), a.grad().data(), b.grad().data()};
    }

    private static void same(float[] gate, float[] up, String what) {
        float[] g = new float[gate.length];
        for (int i = 0; i < g.length; i++) {
            g[i] = 0.5f - (i % 5) * 0.375f;
        }
        float[][] fused = run(gate, up, g, true);
        float[][] plain = run(gate, up, g, false);
        String[] parts = {"result", "gradient of gate", "gradient of up"};
        for (int k = 0; k < parts.length; k++) {
            assertArrayEquals(plain[k], fused[k], what + ": " + parts[k]);
        }
    }

    private static float[] random(Random random, int n, double scale) {
        float[] numbers = new float[n];
        for (int i = 0; i < n; i++) {
            numbers[i] = (float) (random.nextGaussian() * scale);
        }
        return numbers;
    }

    @Test
    void everyLengthAroundAVector() {
        Random random = new Random(11);
        for (int n = 1; n <= 37; n++) {
            same(random(random, n, 4), random(random, n, 1), "length " + n);
        }
    }

    @Test
    void bigAndSmallNumbersInfinitiesAndNaN() {
        float inf = Float.POSITIVE_INFINITY;
        float[] gate = {-1e30f, -100f, -88f, -87f, -30f, -1.28f, -0f, 0f, 1e-3f, 30f, 88f, 1e30f, inf, -inf, Float.NaN,
                        2f, 2f, -2f};
        float[] up = {3f, -2f, 1f, 0.5f, 7f, -1f, 1f, 1f, 2f, -3f, 1f, 1f, 1f, 1f, 1f, inf, Float.NaN, -inf};
        same(gate, up, "edges");
    }

    @Test
    void theSameNumbersWithAnyNumberOfThreads() {
        int before = Threads.count();
        Random random = new Random(13);
        int n = 3 * Threads.PIECE + 5;  // several pieces, none of them a whole number of vectors
        float[] gate = random(random, n, 6);
        float[] up = random(random, n, 1);
        float[] g = random(random, n, 1);
        try {
            Threads.use(1);
            float[][] one = run(gate, up, g, true);
            Threads.use(3);
            float[][] three = run(gate, up, g, true);
            float[][] plain = run(gate, up, g, false);
            for (int k = 0; k < one.length; k++) {
                assertArrayEquals(one[k], three[k], "1 and 3 threads, part " + k);
                assertArrayEquals(plain[k], three[k], "one pass and written out, part " + k);
            }
        } finally {
            Threads.use(before);
        }
    }

    @Test
    void differentShapesTakeTheWrittenOutPath() {
        Tensor gate = Torch.tensor(new float[] {1f, -2f, 3f, -4f}, 2, 2);
        Tensor up = Torch.tensor(2f, 3f);
        assertArrayEquals(gate.silu().mul(up).data(), SwiGlu.apply(gate, up).data());
        assertEquals(gate.shape(), SwiGlu.apply(gate, up).shape());
    }
}
