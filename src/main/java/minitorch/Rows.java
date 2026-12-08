package minitorch;

/**
 * Loops over one row of numbers (n numbers of an array, from place {@code at}): the sums that softmax,
 * cross-entropy and the norms are made of. With Java's vector module they run in {@link VectorRows}, several
 * numbers per instruction; without it, in the plain loops here. The two give the same result up to the last bits.
 *
 * <p>A row's result depends only on the row, never on the number of threads.
 */
public final class Rows {
    private Rows() {
    }

    /** The biggest number (minus infinity for an empty row; NaN if there is a NaN). */
    public static float max(float[] x, int at, int n) {
        if (Matrix.VECTORS) {
            return VectorRows.max(x, at, n);
        }
        float top = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            top = Math.max(top, x[at + i]);
        }
        return top;
    }

    /** The sum of e^(x - shift), for a shift that is at least every x (the row's biggest number). */
    public static double sumExp(float[] x, int at, int n, float shift) {
        if (Matrix.VECTORS) {
            return VectorRows.sumExp(x, at, n, shift);
        }
        double sum = 0;
        for (int i = 0; i < n; i++) {
            sum += Math.exp(x[at + i] - shift);
        }
        return sum;
    }

    /**
     * The logarithm of the sum of e^(x - top), where top is the row's biggest number. The biggest number's own
     * share is exactly 1, so the others are added up without it and log(1 + rest) is taken: when one score is far
     * above the rest (a sure answer), the small rest keeps all its digits.
     */
    public static double logSumExp(float[] x, int at, int n, float top) {
        if (Float.isInfinite(top) || Float.isNaN(top)) {  // also the empty row; the plain sum gives PyTorch's result
            return Math.log(sumExp(x, at, n, top));
        }
        int first = 0;
        while (x[at + first] != top) {
            first++;
        }
        return Math.log1p(sumExp(x, at, first, top) + sumExp(x, at + first + 1, n - first - 1, top));
    }

    /** y = e^(x - shift) * scale, for a shift that is at least every x. */
    public static void expScaled(float[] x, int at, int n, float shift, float scale, float[] y, int yAt) {
        if (Matrix.VECTORS) {
            VectorRows.expScaled(x, at, n, shift, scale, y, yAt);
            return;
        }
        for (int i = 0; i < n; i++) {
            y[yAt + i] = (float) (Math.exp(x[at + i] - shift) * scale);
        }
    }

    public static double sum(float[] x, int at, int n) {
        if (Matrix.VECTORS) {
            return VectorRows.sum(x, at, n);
        }
        double sum = 0;
        for (int i = 0; i < n; i++) {
            sum += x[at + i];
        }
        return sum;
    }

    /** The sum of (x - shift) squared. */
    public static double sumSquares(float[] x, int at, int n, float shift) {
        if (Matrix.VECTORS) {
            return VectorRows.sumSquares(x, at, n, shift);
        }
        double sum = 0;
        for (int i = 0; i < n; i++) {
            double moved = x[at + i] - shift;
            sum += moved * moved;
        }
        return sum;
    }

    /** The sum of a * b. */
    public static double dot(float[] a, int aAt, float[] b, int bAt, int n) {
        if (Matrix.VECTORS) {
            return VectorRows.dot(a, aAt, b, bAt, n);
        }
        double sum = 0;
        for (int i = 0; i < n; i++) {
            sum += (double) a[aAt + i] * b[bAt + i];
        }
        return sum;
    }

    /** The sum of a * b * c. */
    public static double dot(float[] a, int aAt, float[] b, int bAt, float[] c, int cAt, int n) {
        if (Matrix.VECTORS) {
            return VectorRows.dot(a, aAt, b, bAt, c, cAt, n);
        }
        double sum = 0;
        for (int i = 0; i < n; i++) {
            sum += (double) a[aAt + i] * b[bAt + i] * c[cAt + i];
        }
        return sum;
    }
}
