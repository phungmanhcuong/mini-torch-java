package minitorch;

/**
 * A table of 32-bit numbers with rows and columns, for the one piece of matrix arithmetic that takes almost all of
 * a training step: the product. {@link Tensor#matmul} uses it inside and returns a tensor.
 *
 * <p>A Matrix is a way of reading numbers that lie in an array, not a copy of them: a tensor's own numbers can be
 * read as a table at no cost, and so can one table out of a longer array ({@link #part}). The numbers lie row after
 * row. {@link #transpose} copies nothing either: it gives the same numbers read the other way (a "turned" table,
 * which lies column after column), and the product knows how to read both. A Matrix is plain numbers: it does not
 * remember how it was made, so no gradient flows through it. Only a {@link Tensor} does that.
 *
 * <p>{@link #times} hands the arrays to a {@link MatrixProduct}: the fast vector loops when Java has them, the plain
 * loops otherwise.
 */
public final class Matrix {
    /**
     * Whether the faster product ({@link VectorMatMul}) can run: Java was started with
     * {@code --add-modules jdk.incubator.vector}. Without it, the plain loops of {@link MatMul} do the work.
     */
    static final boolean VECTORS = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent();

    /** The product in use, chosen once: every {@link #times} goes through it. */
    private static final MatrixProduct PRODUCT = VECTORS ? new VectorMatMul() : new MatMul();

    private final float[] data;
    private final int from;
    private final int rows;
    private final int columns;
    private final boolean turned;  // the numbers lie column after column

    /** The whole array as a (rows x columns) table. */
    public Matrix(float[] data, int rows, int columns) {
        this(whole(data, rows, columns), 0, rows, columns, false);
    }

    /** The array, if it holds exactly a (rows x columns) table. */
    private static float[] whole(float[] data, int rows, int columns) {
        if (rows < 0 || columns < 0 || (long) rows * columns != data.length) {
            throw new IllegalArgumentException("a " + rows + " x " + columns + " matrix does not hold " + data.length
                                               + " numbers");
        }
        return data;
    }

    private Matrix(float[] data, int from, int rows, int columns, boolean turned) {
        if (from < 0 || rows < 0 || columns < 0 || (long) from + (long) rows * columns > data.length) {
            throw new IndexOutOfBoundsException("a " + rows + " x " + columns + " table from number " + from
                                                + " does not lie inside an array of " + data.length);
        }
        this.data = data;
        this.from = from;
        this.rows = rows;
        this.columns = columns;
        this.turned = turned;
    }

    /** One (rows x columns) table inside a longer array, starting at number {@code from}. Nothing is copied. */
    public static Matrix part(float[] source, int from, int rows, int columns) {
        return new Matrix(source, from, rows, columns, false);
    }

    /** The matrix product A . B on all threads, as a new array, row after row: (m x k) times (k x n) gives (m x n). */
    public float[] times(Matrix other) {
        float[] product = new float[rows * other.columns];
        timesInto(other, product, 0, true);
        return product;
    }

    /**
     * The product written into {@code target} from number {@code at}, where zeros must be; on all threads or, for
     * many small products that are themselves shared out between threads, on this thread only.
     */
    public void timesInto(Matrix other, float[] target, int at, boolean allThreads) {
        if (columns != other.rows) {
            throw new IllegalArgumentException("cannot multiply " + this + " by " + other + ": the first one's columns "
                                               + "must match the second one's rows");
        }
        PRODUCT.multiply(data, from, turned, other.data, other.from, other.turned, target, at, rows, columns,
                         other.columns, allThreads);
    }

    /** Rows become columns: (rows x columns) gives (columns x rows). The same numbers, read the other way. */
    public Matrix transpose() {
        return new Matrix(data, from, columns, rows, !turned);
    }

    @Override
    public String toString() {
        return "Matrix(" + rows + " x " + columns + ")";
    }
}
