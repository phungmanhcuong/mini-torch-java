package minitorch;

import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;

/**
 * Math on every number of a tensor, comparisons and choices (PyTorch: {@code torch.sin}, {@code torch.clamp},
 * {@code torch.eq}, {@code torch.where} and the like). Each one says three things: the kind of its result, the
 * function, and the chain rule for one number; the loops are those of {@link Wide}.
 */
final class MathOps {
    private static final double TWO_OVER_ROOT_PI = 2.0 / Math.sqrt(Math.PI);
    private static final double LN2 = Math.log(2.0);
    private static final double LN10 = Math.log(10.0);
    /** For a result that is true/false: it never has a gradient, so no rule is ever asked. */
    private static final Wide.Rule2 NO_RULE = (g, a, b) -> 0.0;

    private MathOps() {
    }

    // ----- one tensor: a floating-point result (whole numbers and true/false give FLOAT32, as in PyTorch)

    /** y = f(x) with dy/dx = slope(x, y). */
    interface Slope {
        double at(double x, double y);
    }

    static Tensor smooth(Tensor x, DoubleUnaryOperator f, Slope slope) {
        return Wide.unary(x, x.dtype().orFloat(), f, (g, v, y) -> g * slope.at(v, y));
    }

    static Tensor log2(Tensor x) {
        return smooth(x, v -> Math.log(v) / LN2, (v, y) -> 1.0 / (v * LN2));
    }

    static Tensor log10(Tensor x) {
        return smooth(x, Math::log10, (v, y) -> 1.0 / (v * LN10));
    }

    static Tensor log1p(Tensor x) {
        return smooth(x, Math::log1p, (v, y) -> 1.0 / (1.0 + v));
    }

    static Tensor expm1(Tensor x) {
        return smooth(x, Math::expm1, (v, y) -> y + 1.0);
    }

    static Tensor exp2(Tensor x) {
        return smooth(x, v -> Math.pow(2.0, v), (v, y) -> y * LN2);
    }

    static Tensor sin(Tensor x) {
        return smooth(x, Math::sin, (v, y) -> Math.cos(v));
    }

    static Tensor cos(Tensor x) {
        return smooth(x, Math::cos, (v, y) -> -Math.sin(v));
    }

    static Tensor tan(Tensor x) {
        return smooth(x, Math::tan, (v, y) -> 1.0 + y * y);
    }

    static Tensor asin(Tensor x) {
        return smooth(x, Math::asin, (v, y) -> 1.0 / Math.sqrt(1.0 - v * v));
    }

    static Tensor acos(Tensor x) {
        return smooth(x, Math::acos, (v, y) -> -1.0 / Math.sqrt(1.0 - v * v));
    }

    static Tensor atan(Tensor x) {
        return smooth(x, Math::atan, (v, y) -> 1.0 / (1.0 + v * v));
    }

    static Tensor sinh(Tensor x) {
        return smooth(x, Math::sinh, (v, y) -> Math.cosh(v));
    }

    static Tensor cosh(Tensor x) {
        return smooth(x, Math::cosh, (v, y) -> Math.sinh(v));
    }

    static Tensor asinh(Tensor x) {
        return smooth(x, v -> Math.signum(v) * Math.log(Math.abs(v) + Math.sqrt(v * v + 1.0)),
                      (v, y) -> 1.0 / Math.sqrt(v * v + 1.0));
    }

    static Tensor acosh(Tensor x) {
        return smooth(x, v -> Math.log(v + Math.sqrt(v * v - 1.0)), (v, y) -> 1.0 / Math.sqrt(v * v - 1.0));
    }

    static Tensor atanh(Tensor x) {
        return smooth(x, v -> 0.5 * Math.log1p(2.0 * v / (1.0 - v)), (v, y) -> 1.0 / (1.0 - v * v));
    }

    static Tensor rsqrt(Tensor x) {
        return smooth(x, v -> 1.0 / Math.sqrt(v), (v, y) -> -0.5 * y / v);
    }

    static Tensor reciprocal(Tensor x) {
        return smooth(x, v -> 1.0 / v, (v, y) -> -y * y);
    }

    static Tensor erf(Tensor x) {
        return smooth(x, MathOps::erf, (v, y) -> TWO_OVER_ROOT_PI * Math.exp(-v * v));
    }

    static Tensor erfc(Tensor x) {
        return smooth(x, MathOps::erfc, (v, y) -> -TWO_OVER_ROOT_PI * Math.exp(-v * v));
    }

    /**
     * The error function: 2 / sqrt(pi) times the integral of e^(-t^2) from 0 to x. Java has none. Up to 3 a sum
     * whose terms are all positive, so nothing cancels: e^(-x^2) times the sum of 2^n x^(2n+1) / (1 * 3 * ... *
     * (2n+1)). Beyond 3, 1 minus {@link #erfc}, which is tiny there.
     */
    static double erf(double x) {
        double size = Math.abs(x);
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        if (size > 3.0) {
            return Math.signum(x) * (1.0 - erfcTail(size));
        }
        double term = size;
        double sum = size;
        for (int n = 1; term > sum * 1e-17; n++) {
            term *= 2.0 * size * size / (2 * n + 1);
            sum += term;
        }
        return Math.signum(x) * TWO_OVER_ROOT_PI * Math.exp(-size * size) * sum;
    }

    /** 1 - erf(x), worked out directly where it is small, so that its digits are not lost in the subtraction. */
    static double erfc(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        if (x < 0) {
            return 2.0 - erfc(-x);
        }
        return x < 2.0 ? 1.0 - erf(x) : erfcTail(x);
    }

    /**
     * erfc for x of 2 or more, by its continued fraction: e^(-x^2) / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) /
     * (x + 2 / (x + ...))))), worked out from the inside. 60 levels are enough at x = 2 and more than enough beyond.
     */
    private static double erfcTail(double x) {
        if (x > 27.0) {
            return 0.0;  // below the smallest 64-bit number
        }
        double inner = x;
        for (int k = 60; k >= 1; k--) {
            inner = x + (k / 2.0) / inner;
        }
        return Math.exp(-x * x) / Math.sqrt(Math.PI) / inner;
    }

    // ----- one tensor: the kind stays

    static Tensor square(Tensor x) {
        return Wide.unary(x, x.dtype().orInt(), v -> v * v, (g, v, y) -> g * 2.0 * v);
    }

    /** floor, ceil, round, trunc: flat almost everywhere, so the gradient is 0. Whole numbers stay as they are. */
    static Tensor step(Tensor x, String name, DoubleUnaryOperator f) {
        noBool(x, name);
        return Wide.unary(x, x.dtype(), f, Wide.FLAT);
    }

    static double trunc(double v) {
        return v < 0 ? Math.ceil(v) : Math.floor(v);
    }

    /** The part after the point, with the sign of x: frac(-2.5) is -0.5. */
    static Tensor frac(Tensor x) {
        floatsOnly(x, "frac");
        return Wide.unary(x, x.dtype(), v -> v - trunc(v), (g, v, y) -> g);
    }

    /** -1, 0 or 1; a NaN gives 0, as in PyTorch. The gradient is 0. */
    static Tensor sign(Tensor x) {
        return Wide.unary(x, x.dtype(), v -> Double.isNaN(v) ? 0.0 : Math.signum(v), Wide.FLAT);
    }

    /** NaN, plus infinity and minus infinity replaced by numbers; the gradient of a replaced number is 0. */
    static Tensor nanToNum(Tensor x, double nan, double posinf, double neginf) {
        return Wide.unary(x, x.dtype(), v -> {
            if (Double.isNaN(v)) {
                return nan;
            }
            if (Double.isInfinite(v)) {
                return v > 0 ? posinf : neginf;
            }
            return v;
        }, (g, v, y) -> Double.isFinite(v) ? g : 0.0);
    }

    /** The biggest number of a kind that is not infinite: what nan_to_num puts in place of infinity. */
    static double biggest(DType kind) {
        return kind == DType.FLOAT32 ? Float.MAX_VALUE : Double.MAX_VALUE;
    }

    /**
     * Every number brought into low..high. As in PyTorch 2.15, the gradient is 1 strictly inside and 0 outside and
     * on the bounds (clampMin and clampMax too). With {@code whole} bounds, whole numbers stay whole; otherwise they become FLOAT32.
     */
    static Tensor clamp(Tensor x, double low, double high, boolean whole) {
        return Wide.unary(x, WideOps.withNumber(x.dtype(), whole), v -> Math.min(Math.max(v, low), high),
                          (g, v, y) -> v > low && v < high ? g : 0.0);
    }

    static Tensor clampMin(Tensor x, double low, boolean whole) {
        return Wide.unary(x, WideOps.withNumber(x.dtype(), whole), v -> Math.max(v, low),
                          (g, v, y) -> v > low ? g : 0.0);
    }

    static Tensor clampMax(Tensor x, double high, boolean whole) {
        return Wide.unary(x, WideOps.withNumber(x.dtype(), whole), v -> Math.min(v, high),
                          (g, v, y) -> v < high ? g : 0.0);
    }

    /** base to the power x, for a plain number as the base (PyTorch: {@code 2.0 ** x}). */
    static Tensor powOfNumber(double base, Tensor x) {
        return smooth(x, v -> Math.pow(base, v), (v, y) -> y * Math.log(base));
    }

    // ----- two tensors, with broadcasting

    /** a to the power b, number by number. Two kinds of whole numbers stay whole; true/false is refused. */
    static Tensor pow(Tensor a, Tensor b) {
        DType kind = a.dtype().promote(b.dtype());
        if (kind == DType.BOOL) {
            throw new IllegalArgumentException("pow does not take two true/false tensors, as in PyTorch");
        }
        return Wide.binary(a, b, kind, Math::pow,
            (g, x, p) -> p == 0 ? 0.0 : g * (p * Math.pow(x, p - 1.0)),
            (g, x, p) -> x == 0 && p >= 0 ? 0.0 : g * (Math.pow(x, p) * Math.log(x)));
    }

    /**
     * The bigger of each pair; a NaN wins. Where the two are equal, each side gets half the gradient; where one is a
     * NaN, both sides get all of it (PyTorch 2.15 does the same).
     */
    static Tensor maximum(Tensor a, Tensor b) {
        return Wide.binary(a, b, a.dtype().promote(b.dtype()), Math::max,
            (g, x, y) -> share(g, x, y, x < y), (g, x, y) -> share(g, x, y, y < x));
    }

    static Tensor minimum(Tensor a, Tensor b) {
        return Wide.binary(a, b, a.dtype().promote(b.dtype()), Math::min,
            (g, x, y) -> share(g, x, y, x > y), (g, x, y) -> share(g, x, y, y > x));
    }

    /** The gradient for one side: none when it lost, half on a tie, all of it otherwise (also next to a NaN). */
    private static double share(double g, double x, double y, boolean lost) {
        if (x == y) {
            return g / 2.0;
        }
        return lost ? 0.0 : g;
    }

    /** The angle of the point (x, y), where this tensor is y (PyTorch: {@code torch.atan2(y, x)}). */
    static Tensor atan2(Tensor y, Tensor x) {
        return Wide.binary(y, x, y.dtype().promote(x.dtype()).orFloat(), Math::atan2,
            (g, a, b) -> g * b / (a * a + b * b), (g, a, b) -> -g * a / (a * a + b * b));
    }

    static Tensor hypot(Tensor a, Tensor b) {
        return Wide.binary(a, b, a.dtype().promote(b.dtype()).orFloat(), Math::hypot,
            (g, x, y) -> g * x / Math.hypot(x, y), (g, x, y) -> g * y / Math.hypot(x, y));
    }

    /** The rest of a / b with the sign of a, as Java's % (PyTorch: {@code torch.fmod}). */
    static Tensor fmod(Tensor a, Tensor b) {
        return Wide.binary(a, b, restKind(a, b, "fmod"), (x, y) -> x % y, (g, x, y) -> g,
                           (g, x, y) -> -g * trunc(x / y));
    }

    /** The rest of a / b with the sign of b, as Python's % (PyTorch: {@code torch.remainder}). */
    static Tensor remainder(Tensor a, Tensor b) {
        return Wide.binary(a, b, restKind(a, b, "remainder"), (x, y) -> x - Math.floor(x / y) * y, (g, x, y) -> g,
                           (g, x, y) -> -g * Math.floor(x / y));
    }

    /**
     * a / b rounded down (PyTorch: {@code a // b}, {@code torch.floor_divide}). The result is cut off from its
     * inputs: PyTorch has no gradient for it and fails in backward().
     */
    static Tensor floorDivide(Tensor a, Tensor b) {
        return Wide.binary(a.detach(), b.detach(), restKind(a, b, "floorDivide"), (x, y) -> Math.floor(x / y),
                           NO_RULE, NO_RULE);
    }

    /** The kind of a rest or a rounded-down division; whole numbers divided by 0 are refused, as in PyTorch. */
    private static DType restKind(Tensor a, Tensor b, String name) {
        DType kind = a.dtype().promote(b.dtype()).orInt();
        if (kind == DType.INT64) {
            for (double value : Wide.of(b)) {
                if (value == 0) {
                    throw new ArithmeticException(name + ": whole numbers divided by 0");
                }
            }
        }
        return kind;
    }

    /** start + weight * (end - start), for floating-point tensors of one kind, as in PyTorch. */
    static Tensor lerp(Tensor start, Tensor end, Tensor weight) {
        floatsOnly(start, "lerp");
        if (end.dtype() != start.dtype() || weight.dtype() != start.dtype()) {
            throw new IllegalArgumentException("lerp needs tensors of one kind, as in PyTorch; these are "
                                               + start.dtype() + ", " + end.dtype() + " and " + weight.dtype());
        }
        return start.add(weight.mul(end.sub(start)));
    }

    // ----- comparisons and true/false

    static Tensor compare(Tensor a, Tensor b, DoubleBinaryOperator f) {
        return Wide.binary(a, b, DType.BOOL, f, NO_RULE, NO_RULE);
    }

    static Tensor compare(Tensor a, double number, DoubleBinaryOperator f) {
        return Wide.unary(a, DType.BOOL, v -> f.applyAsDouble(v, number), Wide.FLAT);
    }

    static double flag(boolean value) {
        return value ? 1.0 : 0.0;
    }

    /** Whether each pair is close: |a - b| is at most atol + rtol * |b|; two equal infinities are close. */
    static Tensor isclose(Tensor a, Tensor b, double rtol, double atol, boolean equalNan) {
        return compare(a, b, (x, y) -> flag(x == y || Math.abs(x - y) <= atol + rtol * Math.abs(y)
                                            || (equalNan && Double.isNaN(x) && Double.isNaN(y))));
    }

    /** Whether two tensors have the same shape and the same numbers (PyTorch: {@code torch.equal}). */
    static boolean equal(Tensor a, Tensor b) {
        if (!a.shape().equals(b.shape())) {
            return false;
        }
        double[] as = Wide.of(a);
        double[] bs = Wide.of(b);
        for (int i = 0; i < as.length; i++) {
            if (as[i] != bs[i]) {
                return false;
            }
        }
        return true;
    }

    static boolean allclose(Tensor a, Tensor b, double rtol, double atol, boolean equalNan) {
        if (a.dtype() != b.dtype()) {
            throw new IllegalArgumentException("allclose needs two tensors of one kind, as in PyTorch; these are "
                                               + a.dtype() + " and " + b.dtype());
        }
        for (double close : Wide.of(isclose(a, b, rtol, atol, equalNan))) {
            if (close == 0) {
                return false;
            }
        }
        return true;
    }

    /**
     * Number by number: a where the condition is true, b where it is false, all three broadcast together
     * (PyTorch: {@code torch.where(condition, a, b)}). The gradient goes to the side that was taken.
     */
    static Tensor where(Tensor condition, Tensor a, Tensor b) {
        if (condition.dtype() != DType.BOOL) {
            throw new IllegalArgumentException("where needs a true/false condition, as in PyTorch; this one is "
                                               + condition.dtype());
        }
        Shape out = condition.shape().broadcast(a.shape()).broadcast(b.shape());
        double[] flags = Wide.of(condition);
        double[] as = Wide.of(a);
        double[] bs = Wide.of(b);
        int[] fromFlags = Broadcast.sources(condition.shape(), out);
        int[] fromA = Broadcast.sources(a.shape(), out);
        int[] fromB = Broadcast.sources(b.shape(), out);
        double[] y = new double[out.count()];
        for (int i = 0; i < y.length; i++) {
            y[i] = flags[fromFlags[i]] != 0 ? as[fromA[i]] : bs[fromB[i]];
        }
        return Tensor.result(y, a.dtype().promote(b.dtype()), out, new Tensor[] {a, b}, g -> {
            double[] ga = new double[as.length];
            double[] gb = new double[bs.length];
            for (int i = 0; i < g.length; i++) {
                if (flags[fromFlags[i]] != 0) {
                    ga[fromA[i]] += g[i];
                } else {
                    gb[fromB[i]] += g[i];
                }
            }
            return new double[][] {ga, gb};
        });
    }

    /** A plain number next to a tensor in where(): of the tensor's kind, or FLOAT32 next to whole numbers. */
    static Tensor numberFor(Tensor other, double value) {
        return Torch.scalar(value, other.dtype().orFloat());
    }

    /** value where the mask is true, x elsewhere; the kind of x stays (PyTorch: {@code x.masked_fill(mask, value)}). */
    static Tensor maskedFill(Tensor x, Tensor mask, double value) {
        if (mask.dtype() != DType.BOOL) {
            throw new IllegalArgumentException("maskedFill needs a true/false mask, as in PyTorch; this one is "
                                               + mask.dtype());
        }
        return where(mask, Torch.scalar(value, x.dtype()), x);
    }

    private static void noBool(Tensor x, String operation) {
        if (x.dtype() == DType.BOOL) {
            throw new IllegalArgumentException(operation + " does not take a true/false tensor, as in PyTorch; use "
                                               + "to(DType.INT64) first");
        }
    }

    private static void floatsOnly(Tensor x, String operation) {
        if (!x.dtype().isFloatingPoint()) {
            throw new IllegalArgumentException(operation + " needs floating-point numbers, as in PyTorch; this "
                                               + "tensor is " + x.dtype());
        }
    }
}
