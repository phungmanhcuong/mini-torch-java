package minitorch;

import java.util.Arrays;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

/**
 * The fast loops, with the JDK's vector API (an "incubator" module of Java 17: start Java with
 * {@code --add-modules jdk.incubator.vector}). {@link Matrix} uses them when that module is there.
 *
 * <p>Matrix multiply, C = A . B, all tables row after row. The work is done on small blocks of C, 4 rows by 6
 * vectors of columns (24 columns on an ARM or Apple CPU, where a vector holds 4 numbers). A block's 24 vectors
 * stay in registers while the loop runs down the shared length k: per step it reads 6 vectors of B and 4 numbers
 * of A and does 24 fused multiply-adds ("fma": a * b + c with one rounding).
 *
 * <p>Almost all the speed comes from how that inner loop reads its numbers:
 * <ul>
 * <li>B is first copied into "panels": the 24 columns one block needs, row after row, in an array of its own.
 * <li>The 4 rows of A are copied too, each number already repeated to fill a vector, so the loop only loads.
 * <li>Both copies are read from place 0 with a step that never changes. Java can then prove before the loop
 *     that no read falls outside its array, and leaves the check out of the loop.
 * </ul>
 * With these three, the loop is little more than loads and multiply-adds, and the processor's two multiply-add
 * units are busy almost all the time. Rows of C are shared out between the threads. Columns left over after the
 * wide panels go into panels of 2 vectors; rows left over are padded with zeros and worked out in a small buffer.
 *
 * <p>Each number of C is the sum over k in order (one fma after another), so the result never depends on the number
 * of threads. It differs from the plain loop in {@link MatMul} in the last bits only: an fma rounds once where a
 * multiply and an add round twice.
 */
final class VectorMatMul implements MatrixProduct {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final int LANES = SPECIES.length();
    private static final int ROWS = 4;  // rows of C in one small block
    private static final int WIDE = 6 * LANES;  // columns of C in one small block (6 vectors)
    private static final int NARROW = 2 * LANES;  // columns of a block at the right edge (2 vectors)
    private static final int A_STEP = ROWS * LANES;  // numbers of packed A per step along k
    private static final int DEPTH = 256;  // the part of k done in one pass, so a panel of B stays in the cache

    /**
     * C (m x n) = A (m x k) . B (k x n), as {@link MatrixProduct} describes. All of B is packed first, then each
     * thread takes some rows of C and goes through every pass of the shared length k for them: the threads never wait
     * for each other between passes. A turned table costs nothing extra: the packing reads it the other way.
     */
    @Override
    public void multiply(float[] a, int aAt, boolean aTurned, float[] b, int bAt, boolean bTurned, float[] c, int cAt,
                         int m, int k, int n, boolean parallel) {
        if (m == 0 || n == 0 || k == 0) {
            return;
        }
        int wide = n / WIDE;
        int panels = wide + (n - wide * WIDE + NARROW - 1) / NARROW;
        int blocks = (m + ROWS - 1) / ROWS;
        int passes = (k + DEPTH - 1) / DEPTH;
        float[][][] packed = new float[passes][panels][];
        Threads.Range packing = (first, last) -> {
            for (int i = first; i < last; i++) {
                int pass = i / panels;
                int p = i % panels;
                packed[pass][p] = panel(b, bAt, bTurned, k, n, pass * DEPTH, Math.min(DEPTH, k - pass * DEPTH),
                                        column(p, wide), p < wide ? WIDE : NARROW);
            }
        };
        Threads.Range work = (first, last) -> {
            float[] rowsOfA = new float[A_STEP * Math.min(DEPTH, k)];
            float[] buffer = new float[ROWS * WIDE];
            for (int pass = 0; pass < passes; pass++) {  // the passes in order: each number of C adds up k in order
                int k0 = pass * DEPTH;
                int depth = Math.min(DEPTH, k - k0);
                for (int block = first; block < last; block++) {
                    int r0 = block * ROWS;
                    int rows = Math.min(ROWS, m - r0);
                    repeat(a, aAt, aTurned, m, k, r0, rows, k0, depth, rowsOfA);
                    for (int p = 0; p < panels; p++) {
                        int j0 = column(p, wide);
                        int width = p < wide ? WIDE : NARROW;
                        int real = Math.min(width, n - j0);
                        if (rows == ROWS && real == width) {
                            block(width, rowsOfA, packed[pass][p], depth, c, cAt + r0 * n + j0, n);
                        } else {  // at the right or the bottom edge: in a buffer of a full block's size
                            Arrays.fill(buffer, 0f);
                            for (int r = 0; r < rows; r++) {
                                System.arraycopy(c, cAt + (r0 + r) * n + j0, buffer, r * WIDE, real);
                            }
                            block(width, rowsOfA, packed[pass][p], depth, buffer, 0, WIDE);
                            for (int r = 0; r < rows; r++) {
                                System.arraycopy(buffer, r * WIDE, c, cAt + (r0 + r) * n + j0, real);
                            }
                        }
                    }
                }
            }
        };
        if (parallel) {
            Threads.parallelFor(passes * panels, 4, packing);
            Threads.parallelFor(blocks, 1, work);
        } else {
            packing.run(0, passes * panels);
            work.run(0, blocks);
        }
    }

    /** The first column of panel p: the wide panels come first, then the narrow ones. */
    private static int column(int p, int wide) {
        return p < wide ? p * WIDE : wide * WIDE + (p - wide) * NARROW;
    }

    /** Rows k0 to k0 + depth of B, columns j0 to j0 + width, row after row (zeros past B's last column). */
    private static float[] panel(float[] b, int bAt, boolean turned, int k, int n, int k0, int depth, int j0,
                                 int width) {
        float[] panel = new float[depth * width];
        int real = Math.min(width, n - j0);
        if (turned) {  // B is stored column after column: each of its columns is a run of numbers
            for (int j = 0; j < real; j++) {
                int from = bAt + (j0 + j) * k + k0;
                for (int kk = 0; kk < depth; kk++) {
                    panel[kk * width + j] = b[from + kk];
                }
            }
        } else {
            for (int kk = 0; kk < depth; kk++) {
                System.arraycopy(b, bAt + (k0 + kk) * n + j0, panel, kk * width, real);
            }
        }
        return panel;
    }

    /**
     * Columns k0 to k0 + depth of {@code rows} rows of A (1 to 4, from row r0), each number repeated to fill a
     * vector: for step kk, the vector of row r is at (kk * 4 + r) vectors. Missing rows are zeros.
     */
    private static void repeat(float[] a, int aAt, boolean turned, int m, int k, int r0, int rows, int k0, int depth,
                               float[] out) {
        for (int r = 0; r < ROWS; r++) {
            if (r >= rows) {
                for (int kk = 0; kk < depth; kk++) {
                    FloatVector.zero(SPECIES).intoArray(out, kk * A_STEP + r * LANES);
                }
            } else if (turned) {  // A is stored column after column: a row of A is every m-th number
                int from = aAt + k0 * m + r0 + r;
                for (int kk = 0; kk < depth; kk++) {
                    FloatVector.broadcast(SPECIES, a[from + kk * m]).intoArray(out, kk * A_STEP + r * LANES);
                }
            } else {
                int from = aAt + (r0 + r) * k + k0;
                for (int kk = 0; kk < depth; kk++) {
                    FloatVector.broadcast(SPECIES, a[from + kk]).intoArray(out, kk * A_STEP + r * LANES);
                }
            }
        }
    }

    private static void block(int width, float[] rowsOfA, float[] panel, int depth, float[] c, int c0, int stride) {
        if (width == WIDE) {
            fourBySix(rowsOfA, panel, depth, c, c0, stride);
        } else {
            fourByTwo(rowsOfA, panel, depth, c, c0, stride);
        }
    }

    /** The main case: 4 rows by 6 vectors of C, in 24 registers. C is at c0, its rows {@code stride} apart. */
    private static void fourBySix(float[] rowsOfA, float[] panel, int depth, float[] c, int c0, int stride) {
        int c1 = c0 + stride;
        int c2 = c1 + stride;
        int c3 = c2 + stride;
        FloatVector s00 = FloatVector.fromArray(SPECIES, c, c0);
        FloatVector s01 = FloatVector.fromArray(SPECIES, c, c0 + LANES);
        FloatVector s02 = FloatVector.fromArray(SPECIES, c, c0 + 2 * LANES);
        FloatVector s03 = FloatVector.fromArray(SPECIES, c, c0 + 3 * LANES);
        FloatVector s04 = FloatVector.fromArray(SPECIES, c, c0 + 4 * LANES);
        FloatVector s05 = FloatVector.fromArray(SPECIES, c, c0 + 5 * LANES);
        FloatVector s10 = FloatVector.fromArray(SPECIES, c, c1);
        FloatVector s11 = FloatVector.fromArray(SPECIES, c, c1 + LANES);
        FloatVector s12 = FloatVector.fromArray(SPECIES, c, c1 + 2 * LANES);
        FloatVector s13 = FloatVector.fromArray(SPECIES, c, c1 + 3 * LANES);
        FloatVector s14 = FloatVector.fromArray(SPECIES, c, c1 + 4 * LANES);
        FloatVector s15 = FloatVector.fromArray(SPECIES, c, c1 + 5 * LANES);
        FloatVector s20 = FloatVector.fromArray(SPECIES, c, c2);
        FloatVector s21 = FloatVector.fromArray(SPECIES, c, c2 + LANES);
        FloatVector s22 = FloatVector.fromArray(SPECIES, c, c2 + 2 * LANES);
        FloatVector s23 = FloatVector.fromArray(SPECIES, c, c2 + 3 * LANES);
        FloatVector s24 = FloatVector.fromArray(SPECIES, c, c2 + 4 * LANES);
        FloatVector s25 = FloatVector.fromArray(SPECIES, c, c2 + 5 * LANES);
        FloatVector s30 = FloatVector.fromArray(SPECIES, c, c3);
        FloatVector s31 = FloatVector.fromArray(SPECIES, c, c3 + LANES);
        FloatVector s32 = FloatVector.fromArray(SPECIES, c, c3 + 2 * LANES);
        FloatVector s33 = FloatVector.fromArray(SPECIES, c, c3 + 3 * LANES);
        FloatVector s34 = FloatVector.fromArray(SPECIES, c, c3 + 4 * LANES);
        FloatVector s35 = FloatVector.fromArray(SPECIES, c, c3 + 5 * LANES);
        for (int kk = 0; kk < depth; kk++) {
            int ia = kk * A_STEP;  // both places are the loop counter times a constant: no check stays in the loop
            int ib = kk * WIDE;
            FloatVector x0 = FloatVector.fromArray(SPECIES, rowsOfA, ia);
            FloatVector x1 = FloatVector.fromArray(SPECIES, rowsOfA, ia + LANES);
            FloatVector x2 = FloatVector.fromArray(SPECIES, rowsOfA, ia + 2 * LANES);
            FloatVector x3 = FloatVector.fromArray(SPECIES, rowsOfA, ia + 3 * LANES);
            FloatVector b = FloatVector.fromArray(SPECIES, panel, ib);
            s00 = x0.fma(b, s00);
            s10 = x1.fma(b, s10);
            s20 = x2.fma(b, s20);
            s30 = x3.fma(b, s30);
            b = FloatVector.fromArray(SPECIES, panel, ib + LANES);
            s01 = x0.fma(b, s01);
            s11 = x1.fma(b, s11);
            s21 = x2.fma(b, s21);
            s31 = x3.fma(b, s31);
            b = FloatVector.fromArray(SPECIES, panel, ib + 2 * LANES);
            s02 = x0.fma(b, s02);
            s12 = x1.fma(b, s12);
            s22 = x2.fma(b, s22);
            s32 = x3.fma(b, s32);
            b = FloatVector.fromArray(SPECIES, panel, ib + 3 * LANES);
            s03 = x0.fma(b, s03);
            s13 = x1.fma(b, s13);
            s23 = x2.fma(b, s23);
            s33 = x3.fma(b, s33);
            b = FloatVector.fromArray(SPECIES, panel, ib + 4 * LANES);
            s04 = x0.fma(b, s04);
            s14 = x1.fma(b, s14);
            s24 = x2.fma(b, s24);
            s34 = x3.fma(b, s34);
            b = FloatVector.fromArray(SPECIES, panel, ib + 5 * LANES);
            s05 = x0.fma(b, s05);
            s15 = x1.fma(b, s15);
            s25 = x2.fma(b, s25);
            s35 = x3.fma(b, s35);
        }
        s00.intoArray(c, c0);
        s01.intoArray(c, c0 + LANES);
        s02.intoArray(c, c0 + 2 * LANES);
        s03.intoArray(c, c0 + 3 * LANES);
        s04.intoArray(c, c0 + 4 * LANES);
        s05.intoArray(c, c0 + 5 * LANES);
        s10.intoArray(c, c1);
        s11.intoArray(c, c1 + LANES);
        s12.intoArray(c, c1 + 2 * LANES);
        s13.intoArray(c, c1 + 3 * LANES);
        s14.intoArray(c, c1 + 4 * LANES);
        s15.intoArray(c, c1 + 5 * LANES);
        s20.intoArray(c, c2);
        s21.intoArray(c, c2 + LANES);
        s22.intoArray(c, c2 + 2 * LANES);
        s23.intoArray(c, c2 + 3 * LANES);
        s24.intoArray(c, c2 + 4 * LANES);
        s25.intoArray(c, c2 + 5 * LANES);
        s30.intoArray(c, c3);
        s31.intoArray(c, c3 + LANES);
        s32.intoArray(c, c3 + 2 * LANES);
        s33.intoArray(c, c3 + 3 * LANES);
        s34.intoArray(c, c3 + 4 * LANES);
        s35.intoArray(c, c3 + 5 * LANES);
    }

    /** The right edge: 4 rows by 2 vectors of C. */
    private static void fourByTwo(float[] rowsOfA, float[] panel, int depth, float[] c, int c0, int stride) {
        int c1 = c0 + stride;
        int c2 = c1 + stride;
        int c3 = c2 + stride;
        FloatVector s00 = FloatVector.fromArray(SPECIES, c, c0);
        FloatVector s01 = FloatVector.fromArray(SPECIES, c, c0 + LANES);
        FloatVector s10 = FloatVector.fromArray(SPECIES, c, c1);
        FloatVector s11 = FloatVector.fromArray(SPECIES, c, c1 + LANES);
        FloatVector s20 = FloatVector.fromArray(SPECIES, c, c2);
        FloatVector s21 = FloatVector.fromArray(SPECIES, c, c2 + LANES);
        FloatVector s30 = FloatVector.fromArray(SPECIES, c, c3);
        FloatVector s31 = FloatVector.fromArray(SPECIES, c, c3 + LANES);
        for (int kk = 0; kk < depth; kk++) {
            int ia = kk * A_STEP;
            int ib = kk * NARROW;
            FloatVector x0 = FloatVector.fromArray(SPECIES, rowsOfA, ia);
            FloatVector x1 = FloatVector.fromArray(SPECIES, rowsOfA, ia + LANES);
            FloatVector x2 = FloatVector.fromArray(SPECIES, rowsOfA, ia + 2 * LANES);
            FloatVector x3 = FloatVector.fromArray(SPECIES, rowsOfA, ia + 3 * LANES);
            FloatVector b = FloatVector.fromArray(SPECIES, panel, ib);
            s00 = x0.fma(b, s00);
            s10 = x1.fma(b, s10);
            s20 = x2.fma(b, s20);
            s30 = x3.fma(b, s30);
            b = FloatVector.fromArray(SPECIES, panel, ib + LANES);
            s01 = x0.fma(b, s01);
            s11 = x1.fma(b, s11);
            s21 = x2.fma(b, s21);
            s31 = x3.fma(b, s31);
        }
        s00.intoArray(c, c0);
        s01.intoArray(c, c0 + LANES);
        s10.intoArray(c, c1);
        s11.intoArray(c, c1 + LANES);
        s20.intoArray(c, c2);
        s21.intoArray(c, c2 + LANES);
        s30.intoArray(c, c3);
        s31.intoArray(c, c3 + LANES);
    }
}
