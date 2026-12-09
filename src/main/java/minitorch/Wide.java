package minitorch;

import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;

/**
 * The plain loops that work for every kind of number ({@link DType}): each number is read as a 64-bit float, the
 * result is worked out in 64 bits and stored in the kind the operation asks for. They are slower than the 32-bit
 * loops of {@link Tensor}, which the usual operations on FLOAT32 tensors keep using; everything else runs here:
 * 64-bit tensors, whole numbers, true/false, mixed kinds, and the operations that have no fast loop.
 */
final class Wide {
    /** The chain rule of an operation on one tensor, for one number: the gradient of x from g, x and the result y. */
    interface Rule1 {
        double back(double g, double x, double y);
    }

    /** The chain rule of an operation on two tensors, for one number: the gradient of one side from g, a and b. */
    interface Rule2 {
        double back(double g, double a, double b);
    }

    /** For an operation that is flat almost everywhere (floor, sign, a comparison): the gradient is 0. */
    static final Rule1 FLAT = (g, x, y) -> 0.0;

    private Wide() {
    }

    static double[] widen(float[] narrow) {
        double[] wide = new double[narrow.length];
        for (int i = 0; i < wide.length; i++) {
            wide[i] = narrow[i];
        }
        return wide;
    }

    static float[] narrow(double[] wide) {
        float[] narrow = new float[wide.length];
        for (int i = 0; i < narrow.length; i++) {
            narrow[i] = (float) wide[i];
        }
        return narrow;
    }

    /** A copy of a gradient array of either kind. */
    static Object copy(Object array) {
        return array instanceof float[] narrow ? narrow.clone() : ((double[]) array).clone();
    }

    static double[] plus(double[] a, double[] b) {
        double[] sum = new double[a.length];
        for (int i = 0; i < sum.length; i++) {
            sum[i] = a[i] + b[i];
        }
        return sum;
    }

    /**
     * A tensor's numbers as 64-bit floats, for reading only: the tensor's own array when it keeps one, a copy for a
     * FLOAT32 tensor.
     */
    static double[] of(Tensor tensor) {
        double[] wide = tensor.wideData();
        return wide != null ? wide : widen(tensor.narrowData());
    }

    /** y = f(x) for every number, stored as {@code kind}; the gradient of x is rule(g, x, y). */
    static Tensor unary(Tensor x, DType kind, DoubleUnaryOperator f, Rule1 rule) {
        double[] xs = of(x);
        double[] y = new double[xs.length];
        for (int i = 0; i < y.length; i++) {
            y[i] = kind.cast(f.applyAsDouble(xs[i]));  // as stored, so that the rule sees the result the tensor holds
        }
        return Tensor.result(y, kind, x.shape(), new Tensor[] {x}, g -> {
            double[] back = new double[g.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = rule.back(g[i], xs[i], y[i]);
            }
            return new double[][] {back};
        });
    }

    /**
     * y = f(a, b) with broadcasting, stored as {@code kind}. The gradient of each side is its rule(g, a, b), added
     * up over every place where a number of that side was repeated.
     */
    static Tensor binary(Tensor a, Tensor b, DType kind, DoubleBinaryOperator f, Rule2 ruleA, Rule2 ruleB) {
        Shape out = a.shape().broadcast(b.shape());
        double[] as = of(a);
        double[] bs = of(b);
        int[] fromA = Broadcast.sources(a.shape(), out);
        int[] fromB = Broadcast.sources(b.shape(), out);
        double[] y = new double[out.count()];
        for (int i = 0; i < y.length; i++) {
            y[i] = f.applyAsDouble(as[fromA[i]], bs[fromB[i]]);
        }
        boolean forA = a.requiresGrad();  // as they are now: the work is skipped for a side that wants no gradient
        boolean forB = b.requiresGrad();
        return Tensor.result(y, kind, out, new Tensor[] {a, b}, g -> new double[][] {
            forA ? back(g, as, bs, fromA, fromB, ruleA, true) : null,
            forB ? back(g, as, bs, fromA, fromB, ruleB, false) : null});
    }

    private static double[] back(double[] g, double[] as, double[] bs, int[] fromA, int[] fromB, Rule2 rule,
                                 boolean forA) {
        double[] back = new double[forA ? as.length : bs.length];
        int[] to = forA ? fromA : fromB;
        for (int i = 0; i < g.length; i++) {
            back[to[i]] += rule.back(g[i], as[fromA[i]], bs[fromB[i]]);
        }
        return back;
    }

    /**
     * Numbers moved around: number i of the result is number from[i] of x. Slicing, reordering axes, repeating and
     * picking are all this. The gradient goes back the same way, added up where a number was used more than once.
     * The kind stays; a FLOAT32 tensor stays in 32 bits.
     */
    static Tensor pick(Tensor x, Shape out, int[] from) {
        float[] narrow = x.narrowData();
        if (narrow != null) {
            float[] y = new float[from.length];
            for (int i = 0; i < y.length; i++) {
                y[i] = narrow[from[i]];
            }
            return Tensor.result(y, out, new Tensor[] {x}, g -> {
                float[] back = new float[narrow.length];
                for (int i = 0; i < g.length; i++) {
                    back[from[i]] += g[i];
                }
                return new float[][] {back};
            }).ownNotRead();
        }
        double[] wide = x.wideData();
        double[] y = new double[from.length];
        for (int i = 0; i < y.length; i++) {
            y[i] = wide[from[i]];
        }
        return Tensor.made(y, x.dtype(), out, new Tensor[] {x}, g -> {
            double[] back = new double[wide.length];
            for (int i = 0; i < g.length; i++) {
                back[from[i]] += g[i];
            }
            return new double[][] {back};
        }).ownNotRead();
    }
}
