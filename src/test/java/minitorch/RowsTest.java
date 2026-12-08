package minitorch;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * The loops over one row against the same sums written out with 64-bit numbers, for lengths below, at and above a
 * vector's size on any processor, and from a place inside a longer array.
 */
class RowsTest {
    private static final int[] LENGTHS = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 257};
    private static final int AT = 5;  // every row starts here, inside a longer array

    private static float[] random(int count, long seed) {
        Random random = new Random(seed);
        float[] numbers = new float[count];
        for (int i = 0; i < count; i++) {
            numbers[i] = (float) random.nextGaussian();
        }
        return numbers;
    }

    private static void assertClose(double expected, double actual, double size, String what) {
        assertEquals(expected, actual, 2e-6 * size + 1e-7, what);
    }

    @Test
    void maxSumAndTheTwoSumsOfProducts() {
        for (int n : LENGTHS) {
            float[] x = random(AT + n + 3, n);
            float[] y = random(AT + n + 9, n + 1000);
            double top = Double.NEGATIVE_INFINITY;
            double sum = 0;
            double size = 0;
            double squares = 0;
            double dot = 0;
            double dotSize = 0;
            for (int i = 0; i < n; i++) {
                top = Math.max(top, x[AT + i]);
                sum += x[AT + i];
                size += Math.abs(x[AT + i]);
                squares += (x[AT + i] - 0.25) * (x[AT + i] - 0.25);
                dot += (double) x[AT + i] * y[2 + i];
                dotSize += Math.abs((double) x[AT + i] * y[2 + i]);
            }
            assertEquals((float) top, Rows.max(x, AT, n), "max of " + n);
            assertClose(sum, Rows.sum(x, AT, n), size, "sum of " + n);
            assertClose(squares, Rows.sumSquares(x, AT, n, 0.25f), squares, "sum of squares of " + n);
            assertClose(dot, Rows.dot(x, AT, y, 2, n), dotSize, "sum of products of " + n);
        }
    }

    @Test
    void eToThePowerOfEveryNumber() {
        for (int n : LENGTHS) {
            float[] x = random(AT + n + 3, n);
            for (int i = 0; i < n; i += 5) {
                x[AT + i] *= 20f;  // a wide range: far below the biggest number as well
            }
            float top = Rows.max(x, AT, n);
            float[] y = new float[n + 4];
            Rows.expScaled(x, AT, n, top, 0.5f, y, 2);
            double sum = 0;
            for (int i = 0; i < n; i++) {
                double exact = Math.exp(x[AT + i] - top);
                sum += exact;
                assertClose(exact * 0.5, y[2 + i], exact * 0.5, "e^x of number " + i + " of " + n);
            }
            assertClose(sum, Rows.sumExp(x, AT, n, top), sum, "sum of e^x of " + n);
            if (n > 0) {
                assertEquals(Math.log(sum), Rows.logSumExp(x, AT, n, top), 2e-6, "log of the sum of e^x of " + n);
            }
            assertEquals(0f, y[0], "nothing is written in front of the row");
            assertEquals(0f, y[n + 2], "nothing is written behind the row");
        }
    }

    @Test
    void eToThePowerAtTheEdges() {
        for (int n : new int[] {3, 4, 8, 16, 19, 40}) {
            float[] x = new float[n];
            x[0] = Float.NEGATIVE_INFINITY;  // gives 0
            x[1] = -200f;  // too small for a 32-bit number: 0
            x[2] = -87f;  // just above the smallest normal result
            float[] y = new float[n];
            Rows.expScaled(x, 0, n, 0f, 1f, y, 0);
            assertEquals(0f, y[0]);
            assertEquals(0f, y[1]);
            assertEquals(Math.exp(-87.0), y[2], 2e-6 * Math.exp(-87.0));
            for (int i = 3; i < n; i++) {
                assertEquals(1f, y[i], 2e-6f);
            }
            assertEquals(n - 3 + Math.exp(-87.0), Rows.sumExp(x, 0, n, 0f), 1e-5);
            x[n - 1] = Float.NaN;  // a NaN stays a NaN, in its own place only
            Rows.expScaled(x, 0, n, 0f, 1f, y, 0);
            assertTrue(Float.isNaN(y[n - 1]));
            assertEquals(0f, y[0]);
            assertTrue(Double.isNaN(Rows.sumExp(x, 0, n, 0f)));
            assertTrue(Float.isNaN(Rows.max(x, 0, n)));
        }
    }

    @Test
    void theLogOfTheSumKeepsSmallRestsAndPyTorchsSpecialCases() {
        float[] sure = new float[40];
        java.util.Arrays.fill(sure, -30f);
        sure[17] = 5f;  // one score far above the rest: the rest is 39 * e^-35
        assertEquals(39 * Math.exp(-35.0), Rows.logSumExp(sure, 0, 40, 5f), 1e-6 * 39 * Math.exp(-35.0));
        float[] infinite = {1f, Float.POSITIVE_INFINITY, 2f, 0f, 0f, 0f, 0f, 0f, 0f};
        assertTrue(Double.isNaN(Rows.logSumExp(infinite, 0, 9, Float.POSITIVE_INFINITY)));
        assertEquals(Double.NEGATIVE_INFINITY, Rows.logSumExp(new float[0], 0, 0, Float.NEGATIVE_INFINITY));
        assertEquals(Float.NEGATIVE_INFINITY, Rows.max(new float[0], 0, 0));
    }

    @Test
    void theLoopsOfTheNorms() {
        for (int n : LENGTHS) {
            float[] x = random(AT + n + 3, n);
            float[] normed = random(AT + n + 3, n + 2000);
            float[] w = random(n, n + 3000);
            float[] b = random(n, n + 4000);
            float[] y = new float[AT + n + 3];
            Rows.shiftScale(x, AT, n, 0.3f, 1.7f, y, AT);
            for (int i = 0; i < n; i++) {
                assertEquals((x[AT + i] - 0.3f) * 1.7f, y[AT + i], 1e-5f, "shiftScale " + i + " of " + n);
            }
            Rows.scaleByWeights(x, AT, n, w, b, y, AT);
            for (int i = 0; i < n; i++) {
                assertEquals(x[AT + i] * w[i] + b[i], y[AT + i], 1e-5f, "scaleByWeights " + i + " of " + n);
            }
            Rows.scaleByWeights(x, AT, n, w, null, y, AT);
            for (int i = 0; i < n; i++) {
                assertEquals(x[AT + i] * w[i], y[AT + i], 1e-5f, "scaleByWeights without a shift " + i + " of " + n);
            }
            Rows.normGradient(x, AT, n, w, normed, 1.5f, 0.2f, 0.4f, y);
            for (int i = 0; i < n; i++) {
                assertEquals(1.5f * (x[AT + i] * w[i] - 0.2f - normed[AT + i] * 0.4f), y[AT + i], 2e-5f,
                             "normGradient " + i + " of " + n);
            }
            assertEquals(0f, y[AT - 1], "nothing is written in front of the row");
            assertEquals(0f, y[AT + n], "nothing is written behind the row");
            for (boolean withBias : new boolean[] {true, false}) {
                float[] sumBias = withBias ? random(n, 5) : null;
                float[] sumWeight = random(n, 6);
                float[] biasBefore = withBias ? sumBias.clone() : null;
                float[] weightBefore = sumWeight.clone();
                double[] dots = {99, 99};
                Rows.normSums(x, AT, n, w, normed, sumBias, sumWeight, dots);
                double gw = 0;
                double gwNormed = 0;
                double size = 0;
                for (int i = 0; i < n; i++) {
                    gw += (double) x[AT + i] * w[i];
                    gwNormed += (double) x[AT + i] * w[i] * normed[AT + i];
                    size += Math.abs((double) x[AT + i] * w[i]) * (1 + Math.abs(normed[AT + i]));
                    assertEquals(weightBefore[i] + x[AT + i] * normed[AT + i], sumWeight[i], 1e-5f, "sumWeight " + i);
                    if (withBias) {
                        assertEquals(biasBefore[i] + x[AT + i], sumBias[i], 1e-5f, "sumBias " + i);
                    }
                }
                assertClose(gw, dots[0], size, "sum of g * w of " + n);
                assertClose(gwNormed, dots[1], size, "sum of g * w * normed of " + n);
            }
            float[] sums = random(n, 7);
            float[] before = sums.clone();
            Rows.addTo(x, AT, n, sums);
            for (int i = 0; i < n; i++) {
                assertEquals(before[i] + x[AT + i], sums[i], 1e-5f, "addTo " + i + " of " + n);
            }
        }
    }
}
