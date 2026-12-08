package minitorch;

/**
 * One way of working out a matrix product. There are two: {@link MatMul} (plain loops) and {@link VectorMatMul}
 * (the JDK's vector API). {@link Matrix} picks one when the program starts and then calls it without knowing which
 * one it has.
 */
interface MatrixProduct {
    /**
     * C (m x n) = A (m x k) . B (k x n); on all threads when {@code allThreads}. Each number of C must be the sum
     * over k in order, so the result does not depend on the number of threads.
     *
     * <p>Each table is a part of an array, from a given place: A from {@code aAt} in {@code a}, and so on. A and B
     * are stored row after row, or "turned": column after column, which is how the transposed table lies in memory
     * (A turned is a (k x m) table read as its transpose). So a product with a transposed table needs no copy.
     * C is written row after row from {@code cAt}; those numbers of {@code c} must be zeros before.
     */
    void multiply(float[] a, int aAt, boolean aTurned, float[] b, int bAt, boolean bTurned, float[] c, int cAt, int m,
                  int k, int n, boolean allThreads);
}
