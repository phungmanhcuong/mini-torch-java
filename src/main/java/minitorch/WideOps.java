package minitorch;

import java.util.Arrays;

import minitorch.Tensor.Axis;

/**
 * The operations of {@link Tensor} for tensors that are not FLOAT32, or of mixed kinds: the same math and the same
 * gradients as the fast 32-bit loops, written the plain way on 64-bit numbers ({@link Wide}), with PyTorch's rules
 * for the kind of the result.
 */
final class WideOps {
    private static final Wide.Rule2 SAME = (g, a, b) -> g;

    private WideOps() {
    }

    // ----- arithmetic on two tensors

    static Tensor add(Tensor a, Tensor b) {
        return Wide.binary(a, b, a.dtype().promote(b.dtype()), Double::sum, SAME, SAME);
    }

    static Tensor sub(Tensor a, Tensor b) {
        noBool(a, "sub");
        noBool(b, "sub");
        return Wide.binary(a, b, a.dtype().promote(b.dtype()), (x, y) -> x - y, SAME, (g, x, y) -> -g);
    }

    static Tensor mul(Tensor a, Tensor b) {
        return Wide.binary(a, b, a.dtype().promote(b.dtype()), (x, y) -> x * y, (g, x, y) -> g * y, (g, x, y) -> g * x);
    }

    /** A true division: whole numbers give FLOAT32, as in PyTorch. */
    static Tensor div(Tensor a, Tensor b) {
        return Wide.binary(a, b, a.dtype().promote(b.dtype()).orFloat(), (x, y) -> x / y, (g, x, y) -> g / y,
                           (g, x, y) -> -g * (x / y / y));
    }

    // ----- a tensor and a plain number

    /**
     * The kind of "tensor op number", as in PyTorch: a floating-point tensor keeps its kind; whole numbers or
     * true/false with a whole number give INT64, with a number that can have a fraction FLOAT32.
     */
    static DType withNumber(DType kind, boolean whole) {
        if (kind.isFloatingPoint()) {
            return kind;
        }
        return whole ? DType.INT64 : DType.FLOAT32;
    }

    static Tensor add(Tensor x, double n, boolean whole) {
        return Wide.unary(x, withNumber(x.dtype(), whole), v -> v + n, (g, v, y) -> g);
    }

    static Tensor sub(Tensor x, double n, boolean whole) {
        noBool(x, "sub");
        return Wide.unary(x, withNumber(x.dtype(), whole), v -> v - n, (g, v, y) -> g);
    }

    static Tensor mul(Tensor x, double n, boolean whole) {
        return Wide.unary(x, withNumber(x.dtype(), whole), v -> v * n, (g, v, y) -> g * n);
    }

    static Tensor div(Tensor x, double n) {
        return Wide.unary(x, x.dtype().orFloat(), v -> v / n, (g, v, y) -> g / n);
    }

    static Tensor pow(Tensor x, double p, boolean whole) {
        DType kind = withNumber(x.dtype(), whole);
        if (kind == DType.INT64 && p < 0) {
            throw new IllegalArgumentException("whole numbers to a negative whole power are not allowed, as in "
                                               + "PyTorch; use to(DType.FLOAT32) first");
        }
        return Wide.unary(x, kind, v -> Math.pow(v, p), (g, v, y) -> p == 0 ? 0.0 : g * (p * Math.pow(v, p - 1.0)));
    }

    // ----- one tensor, number by number

    static Tensor neg(Tensor x) {
        noBool(x, "neg");
        return Wide.unary(x, x.dtype(), v -> -v, (g, v, y) -> -g);
    }

    static Tensor abs(Tensor x) {
        noBool(x, "abs");
        return Wide.unary(x, x.dtype(), Math::abs, (g, v, y) -> g * Math.signum(v));
    }

    static Tensor relu(Tensor x) {
        noBool(x, "relu");
        return Wide.unary(x, x.dtype(), v -> v <= 0 ? 0.0 : v, (g, v, y) -> v <= 0 ? 0.0 : g);
    }

    static Tensor exp(Tensor x) {
        return Wide.unary(x, x.dtype().orFloat(), Math::exp, (g, v, y) -> g * y);
    }

    static Tensor log(Tensor x) {
        return Wide.unary(x, x.dtype().orFloat(), Math::log, (g, v, y) -> g / v);
    }

    static Tensor sqrt(Tensor x) {
        return Wide.unary(x, x.dtype().orFloat(), Math::sqrt, (g, v, y) -> g / (2.0 * y));
    }

    static Tensor tanh(Tensor x) {
        return Wide.unary(x, x.dtype().orFloat(), Math::tanh, (g, v, y) -> g * (1.0 - y * y));
    }

    static Tensor sigmoid(Tensor x) {
        return Wide.unary(x, x.dtype().orFloat(), WideOps::sigmoid, (g, v, y) -> g * (y * (1.0 - y)));
    }

    static Tensor silu(Tensor x) {
        floatsOnly(x, "silu");
        return Wide.unary(x, x.dtype(), v -> v * sigmoid(v), (g, v, y) -> {
            double s = sigmoid(v);
            return g * (s + v * s * (1.0 - s));
        });
    }

    private static double sigmoid(double v) {
        return 1.0 / (1.0 + Math.exp(-v));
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

    // ----- the matrix product

    /** A table inside an array: the number in row i, column j is at {@code at + i * rowStep + j * columnStep}. */
    private record Table(double[] data, int at, int rowStep, int columnStep) {
        Table transpose() {
            return new Table(data, at, columnStep, rowStep);
        }

        double get(int row, int column) {
            return data[at + row * rowStep + column * columnStep];
        }
    }

    /** Adds the product of x (m by k) and y (k by n) to the m by n table that starts at out[outAt]. */
    private static void addProduct(Table x, Table y, double[] out, int outAt, int[] mkn) {
        for (int i = 0; i < mkn[0]; i++) {
            for (int l = 0; l < mkn[1]; l++) {
                double left = x.get(i, l);
                for (int j = 0; j < mkn[2]; j++) {
                    out[outAt + i * mkn[2] + j] += left * y.get(l, j);
                }
            }
        }
    }

    /** matmul for two tensors with at least two axes each; both must be of one kind, and not true/false. */
    static Tensor matmul(Tensor a, Tensor b) {
        if (a.dtype() != b.dtype() || a.dtype() == DType.BOOL) {
            throw new IllegalArgumentException("matmul needs two tensors of one kind (not true/false), as in "
                                               + "PyTorch; these are " + a.dtype() + " and " + b.dtype());
        }
        int m = a.size(-2);
        int k = a.size(-1);
        int n = b.size(-1);
        Shape batchA = leading(a.shape());
        Shape batchB = leading(b.shape());
        Shape batch = batchA.broadcast(batchB);
        int[] fromA = Broadcast.sources(batchA, batch);
        int[] fromB = Broadcast.sources(batchB, batch);
        double[] as = Wide.of(a);
        double[] bs = Wide.of(b);
        int count = batch.count();
        double[] y = new double[count * m * n];
        for (int t = 0; t < count; t++) {
            addProduct(new Table(as, fromA[t] * m * k, k, 1), new Table(bs, fromB[t] * k * n, n, 1), y, t * m * n,
                       new int[] {m, k, n});
        }
        boolean forA = a.requiresGrad();
        boolean forB = b.requiresGrad();
        return Tensor.result(y, a.dtype(), batch.then(m).then(n), new Tensor[] {a, b}, g -> {
            double[] ga = forA ? new double[as.length] : null;
            double[] gb = forB ? new double[bs.length] : null;
            for (int t = 0; t < count; t++) {
                Table gt = new Table(g, t * m * n, n, 1);
                Table at = new Table(as, fromA[t] * m * k, k, 1);
                Table bt = new Table(bs, fromB[t] * k * n, n, 1);
                if (forA) {  // g times b transposed
                    addProduct(gt, bt.transpose(), ga, fromA[t] * m * k, new int[] {m, n, k});
                }
                if (forB) {  // a transposed times g
                    addProduct(at.transpose(), gt, gb, fromB[t] * k * n, new int[] {k, m, n});
                }
            }
            return new double[][] {ga, gb};
        });
    }

    /** A shape without its last two axes. */
    private static Shape leading(Shape shape) {
        return Shape.of(Arrays.copyOf(shape.sizesForReading(), shape.rank() - 2));
    }

    // ----- shape

    /** Where the numbers of the result come from when the entries {@code picks} are taken along an axis. */
    static int[] along(Axis axis, int[] picks) {
        int[] from = new int[axis.outer() * picks.length * axis.inner()];
        int at = 0;
        for (int o = 0; o < axis.outer(); o++) {
            for (int pick : picks) {
                for (int i = 0; i < axis.inner(); i++) {
                    from[at++] = axis.index(o, pick, i);
                }
            }
        }
        return from;
    }

    /** start, start + 1, ..., end - 1. */
    static int[] range(int start, int end) {
        int[] range = new int[end - start];
        for (int i = 0; i < range.length; i++) {
            range[i] = start + i;
        }
        return range;
    }

    /** Tensors joined along the axis {@code at} into the shape {@code out}; the kind is the biggest of the parts'. */
    static Tensor cat(Tensor[] parts, int at, Shape out) {
        DType kind = parts[0].dtype();
        for (Tensor part : parts) {
            kind = kind.promote(part.dtype());
        }
        Axis whole = Tensor.axisOf(out, at);
        double[] joined = new double[out.count()];
        int[] offsets = new int[parts.length];
        int offset = 0;
        for (int p = 0; p < parts.length; p++) {
            int run = parts[p].size(at) * whole.inner();
            double[] part = Wide.of(parts[p]);
            for (int o = 0; o < whole.outer(); o++) {
                System.arraycopy(part, o * run, joined, whole.index(o, offset, 0), run);
            }
            offsets[p] = offset;
            offset += parts[p].size(at);
        }
        return Tensor.made(joined, kind, out, parts, g -> {
            double[][] back = new double[parts.length][];
            for (int p = 0; p < parts.length; p++) {
                int run = parts[p].size(at) * whole.inner();
                back[p] = new double[parts[p].numel()];
                for (int o = 0; o < whole.outer(); o++) {
                    System.arraycopy(g, whole.index(o, offsets[p], 0), back[p], o * run, run);
                }
            }
            return back;
        });
    }

    // ----- adding up, the biggest number

    /** Whole numbers and true/false add up to INT64, as in PyTorch. */
    static Tensor sum(Tensor x) {
        double[] xs = Wide.of(x);
        double total = 0;
        for (double value : xs) {
            total += value;
        }
        return Tensor.result(new double[] {total}, x.dtype().isFloatingPoint() ? x.dtype() : DType.INT64, Shape.of(),
            new Tensor[] {x}, g -> {
                double[] back = new double[xs.length];
                Arrays.fill(back, g[0]);
                return new double[][] {back};
            });
    }

    static Tensor sum(Tensor x, Axis axis, boolean keepDim) {
        double[] xs = Wide.of(x);
        double[] sums = new double[axis.outer() * axis.inner()];
        for (int o = 0; o < axis.outer(); o++) {
            for (int k = 0; k < axis.along(); k++) {
                for (int i = 0; i < axis.inner(); i++) {
                    sums[o * axis.inner() + i] += xs[axis.index(o, k, i)];
                }
            }
        }
        return Tensor.result(sums, x.dtype().isFloatingPoint() ? x.dtype() : DType.INT64, x.reduced(axis, keepDim),
            new Tensor[] {x}, g -> {
                double[] back = new double[xs.length];
                for (int o = 0; o < axis.outer(); o++) {
                    for (int k = 0; k < axis.along(); k++) {
                        System.arraycopy(g, o * axis.inner(), back, axis.index(o, k, 0), axis.inner());
                    }
                }
                return new double[][] {back};
            });
    }

    /** Along an axis, the place of the biggest number: the first one on a tie; a NaN counts as the biggest. */
    static int[] places(double[] xs, Axis axis) {
        if (axis.along() == 0) {
            throw new IllegalStateException("the biggest number along an axis of size 0");
        }
        int[] places = new int[axis.outer() * axis.inner()];
        for (int o = 0; o < axis.outer(); o++) {
            for (int i = 0; i < axis.inner(); i++) {
                int at = 0;
                for (int k = 1; k < axis.along() && !Double.isNaN(xs[axis.index(o, at, i)]); k++) {
                    double value = xs[axis.index(o, k, i)];
                    if (value > xs[axis.index(o, at, i)] || Double.isNaN(value)) {
                        at = k;
                    }
                }
                places[o * axis.inner() + i] = at;
            }
        }
        return places;
    }

    /** The biggest of all the numbers; ties share the gradient equally. */
    static Tensor max(Tensor x) {
        double[] xs = Wide.of(x);
        if (xs.length == 0) {
            throw new IllegalStateException("max() of a tensor with no numbers");
        }
        double top = xs[places(xs, new Axis(0, 1, xs.length, 1))[0]];
        return Tensor.made(new double[] {top}, x.dtype(), Shape.of(), new Tensor[] {x}, g -> {
            int ties = 0;
            for (double value : xs) {
                ties += isTop(value, top) ? 1 : 0;
            }
            double[] back = new double[xs.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = isTop(xs[i], top) ? g[0] / ties : 0.0;
            }
            return new double[][] {back};
        });
    }

    private static boolean isTop(double value, double top) {
        return value == top || (Double.isNaN(top) && Double.isNaN(value));
    }

    /** The biggest number along one axis; the gradient goes to the first place that holds it. */
    static Tensor max(Tensor x, Axis axis, boolean keepDim) {
        double[] xs = Wide.of(x);
        int[] places = places(xs, axis);
        int[] from = new int[places.length];
        for (int o = 0; o < axis.outer(); o++) {
            for (int i = 0; i < axis.inner(); i++) {
                from[o * axis.inner() + i] = axis.index(o, places[o * axis.inner() + i], i);
            }
        }
        return Wide.pick(x, x.reduced(axis, keepDim), from);
    }

    // ----- scores to probabilities

    /** One line of numbers along an axis, in and out. */
    private interface Line {
        void apply(double[] in, double[] out);
    }

    /** Runs f on every line along the axis: the numbers of the line in, the numbers to put in its place out. */
    private static double[] lines(double[] xs, Axis axis, Line f) {
        double[] y = new double[xs.length];
        double[] in = new double[axis.along()];
        double[] out = new double[axis.along()];
        for (int o = 0; o < axis.outer(); o++) {
            for (int i = 0; i < axis.inner(); i++) {
                for (int k = 0; k < in.length; k++) {
                    in[k] = xs[axis.index(o, k, i)];
                }
                f.apply(in, out);
                for (int k = 0; k < in.length; k++) {
                    y[axis.index(o, k, i)] = out[k];
                }
            }
        }
        return y;
    }

    /** log(sum of e^x) of a line, with the biggest number taken off first so that e^x cannot overflow. */
    private static double logSumExp(double[] line) {
        double top = Double.NEGATIVE_INFINITY;
        for (double value : line) {
            top = Math.max(top, value);
        }
        double total = 0;
        for (double value : line) {
            total += Math.exp(value - top);
        }
        return top + Math.log(total);
    }

    static Tensor softmax(Tensor x, Axis axis) {
        floatsOnly(x, "softmax");
        double[] xs = Wide.of(x);
        double[] y = lines(xs, axis, (in, out) -> {
            double logTotal = logSumExp(in);
            for (int k = 0; k < in.length; k++) {
                out[k] = Math.exp(in[k] - logTotal);
            }
        });
        return Tensor.result(y, x.dtype(), x.shape(), new Tensor[] {x}, g -> {
            double[] gy = new double[g.length];
            for (int i = 0; i < gy.length; i++) {
                gy[i] = g[i] * y[i];
            }
            double[] dots = lines(gy, axis, (in, out) -> Arrays.fill(out, Arrays.stream(in).sum()));
            double[] back = new double[g.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = y[i] * (g[i] - dots[i]);
            }
            return new double[][] {back};
        });
    }

    static Tensor logSoftmax(Tensor x, Axis axis) {
        floatsOnly(x, "logSoftmax");
        double[] xs = Wide.of(x);
        double[] y = lines(xs, axis, (in, out) -> {
            double logTotal = logSumExp(in);
            for (int k = 0; k < in.length; k++) {
                out[k] = in[k] - logTotal;
            }
        });
        return Tensor.result(y, x.dtype(), x.shape(), new Tensor[] {x}, g -> {
            double[] totals = lines(g, axis, (in, out) -> Arrays.fill(out, Arrays.stream(in).sum()));
            double[] back = new double[g.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = g[i] - Math.exp(y[i]) * totals[i];
            }
            return new double[][] {back};
        });
    }
}
