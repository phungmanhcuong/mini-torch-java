package minitorch;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * The matrix product against the sum written out, for sizes that reach every part of it on any processor: the wide
 * blocks, the narrow ones at the right edge, rows left over at the bottom, several passes along the shared length.
 */
class MatrixTest {
    private static final int[][] SIZES = {  // rows of A, shared length, columns of B
        {1, 1, 1}, {3, 5, 2}, {4, 7, 24}, {5, 9, 25}, {2, 600, 3}, {9, 3, 130}, {64, 64, 100}, {37, 300, 210},
        {70, 257, 99}};

    private static float[] random(int count, long seed) {
        Random random = new Random(seed);
        float[] numbers = new float[count];
        for (int i = 0; i < count; i++) {
            numbers[i] = (float) random.nextGaussian();
        }
        return numbers;
    }

    /** The table with rows and columns swapped, as an array of its own. */
    private static float[] turned(float[] table, int rows, int columns) {
        float[] turned = new float[table.length];
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < columns; c++) {
                turned[c * rows + r] = table[r * columns + c];
            }
        }
        return turned;
    }

    private static void assertIsProduct(float[] a, float[] b, int m, int k, int n, float[] c, int at, String what) {
        for (int r = 0; r < m; r++) {
            for (int col = 0; col < n; col++) {
                double sum = 0;
                double size = 0;
                for (int i = 0; i < k; i++) {
                    sum += (double) a[r * k + i] * b[i * n + col];
                    size += Math.abs((double) a[r * k + i] * b[i * n + col]);
                }
                assertEquals(sum, c[at + r * n + col], 1e-5 * size + 1e-6, what + ": row " + r + ", column " + col);
            }
        }
    }

    @Test
    void theProductIsTheSumWrittenOut() {
        for (int[] size : SIZES) {
            int m = size[0];
            int k = size[1];
            int n = size[2];
            float[] a = random(m * k, 1);
            float[] b = random(k * n, 2);
            String what = m + " x " + k + " x " + n;
            assertIsProduct(a, b, m, k, n, new Matrix(a, m, k).times(new Matrix(b, k, n)), 0, what);
        }
    }

    @Test
    void aTransposedTableIsReadInPlace() {
        for (int[] size : SIZES) {
            int m = size[0];
            int k = size[1];
            int n = size[2];
            float[] a = random(m * k, 3);
            float[] b = random(k * n, 4);
            Matrix left = new Matrix(turned(a, m, k), k, m).transpose();  // lies column after column
            Matrix right = new Matrix(turned(b, k, n), n, k).transpose();
            String what = m + " x " + k + " x " + n;
            assertIsProduct(a, b, m, k, n, left.times(new Matrix(b, k, n)), 0, what + ", A turned");
            assertIsProduct(a, b, m, k, n, new Matrix(a, m, k).times(right), 0, what + ", B turned");
            assertIsProduct(a, b, m, k, n, left.times(right), 0, what + ", both turned");
        }
    }

    @Test
    void tablesInsideLongerArraysAndAProductWrittenIntoOne() {
        for (int[] size : SIZES) {
            int m = size[0];
            int k = size[1];
            int n = size[2];
            float[] a = random(m * k, 5);
            float[] b = random(k * n, 6);
            float[] longA = random(7 + m * k + 3, 7);
            float[] longB = random(11 + k * n + 5, 8);
            System.arraycopy(a, 0, longA, 7, a.length);
            System.arraycopy(b, 0, longB, 11, b.length);
            for (boolean allThreads : new boolean[] {true, false}) {
                float[] target = new float[13 + m * n + 2];
                Matrix.part(longA, 7, m, k).timesInto(Matrix.part(longB, 11, k, n), target, 13, allThreads);
                assertIsProduct(a, b, m, k, n, target, 13, m + " x " + k + " x " + n + ", parts");
                for (int i = 0; i < 13; i++) {
                    assertEquals(0f, target[i], "nothing is written in front of the product");
                }
                assertEquals(0f, target[target.length - 1], "nothing is written behind the product");
            }
        }
    }

    @Test
    void emptyTablesGiveAnEmptyOrZeroProduct() {
        assertEquals(0, new Matrix(new float[0], 0, 5).times(new Matrix(new float[15], 5, 3)).length);
        float[] zeros = new Matrix(new float[0], 4, 0).times(new Matrix(new float[0], 0, 3));
        assertEquals(12, zeros.length);
        for (float zero : zeros) {
            assertEquals(0f, zero);
        }
    }

    @Test
    void wrongSizesAreRefused() {
        float[] six = new float[6];
        assertThrows(IllegalArgumentException.class, () -> new Matrix(six, 4, 2));
        assertThrows(IndexOutOfBoundsException.class, () -> Matrix.part(six, 2, 2, 3));
        assertThrows(IndexOutOfBoundsException.class, () -> Matrix.part(six, -1, 1, 1));
        Matrix twoByThree = new Matrix(six, 2, 3);
        assertThrows(IllegalArgumentException.class, () -> twoByThree.times(twoByThree));
        assertEquals("Matrix(2 x 3)", twoByThree.toString());
        assertEquals("Matrix(3 x 2)", twoByThree.transpose().toString());
    }
}
