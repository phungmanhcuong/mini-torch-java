package minitorch;

import java.util.Arrays;

/**
 * Reductions over one axis, several axes or all of them, and the running sums and sorts that work along an axis
 * (PyTorch: {@code sum(dims)}, {@code var}, {@code std}, {@code prod}, {@code logsumexp}, {@code norm},
 * {@code all}, {@code any}, {@code amax}, {@code min}, {@code cumsum}, {@code sort}, {@code topk}).
 *
 * <p>How: the axes to reduce are moved to the end and made one ({@link #toLastAxis}); a kernel then works on each
 * row of that last axis. Moving and joining axes are operations with their own gradient, so each kernel only needs
 * the chain rule for one row. Where an operation can be written with the existing ones (var, std, logsumexp), it is,
 * and its gradient comes from theirs.
 */
final class Reductions {
    private Reductions() {
    }

    /** f(row) for one row of n numbers starting at {@code from}. */
    interface Row {
        double apply(double[] xs, int from, int n);
    }

    /** The gradient of one row: adds g * d f(row) / d x[i] into back[from + i]; y is f(row). */
    interface RowBack {
        void back(double[] xs, int from, int n, double y, double g, double[] back);
    }

    /** For a result that is never differentiable (all, any, a count): no rule is ever asked. */
    private static final RowBack NONE = (xs, from, n, y, g, back) -> { };

    // ----- the axes to reduce

    /** The axes named, counted from the front; all of them when none is named. Refuses an axis named twice. */
    static boolean[] reduced(int rank, int[] dims) {
        boolean[] marked = new boolean[rank];
        if (dims.length == 0) {
            Arrays.fill(marked, true);
            return marked;
        }
        for (int dim : dims) {
            int at = ShapeOps.axis(dim, Math.max(rank, 1));
            if (rank == 0) {
                continue;
            }
            if (marked[at]) {
                throw new IllegalArgumentException("axis " + dim + " is named twice");
            }
            marked[at] = true;
        }
        return marked;
    }

    /** x with the marked axes moved to the end and made one last axis; the other axes keep their order. */
    static Tensor toLastAxis(Tensor x, boolean[] marked) {
        int[] sizes = x.shape().sizesForReading();
        int[] order = new int[sizes.length];
        int[] kept = new int[sizes.length + 1];
        int k = 0;
        int along = 1;
        for (int d = 0; d < sizes.length; d++) {
            if (!marked[d]) {
                order[k] = d;
                kept[k++] = sizes[d];
            }
        }
        int keptCount = k;
        for (int d = 0; d < sizes.length; d++) {
            if (marked[d]) {
                order[k++] = d;
                along *= sizes[d];
            }
        }
        boolean moved = false;
        for (int d = 0; d < order.length; d++) {
            moved |= order[d] != d;
        }
        Tensor y = moved ? x.permute(order) : x;
        kept[keptCount] = along;
        return y.reshape(Arrays.copyOf(kept, keptCount + 1));
    }

    /** The shape of a reduction: the marked axes go, or stay with size 1. */
    static int[] outSizes(Shape shape, boolean[] marked, boolean keepDim) {
        int[] sizes = shape.sizesForReading();
        int[] out = new int[sizes.length];
        int k = 0;
        for (int d = 0; d < sizes.length; d++) {
            if (!marked[d]) {
                out[k++] = sizes[d];
            } else if (keepDim) {
                out[k++] = 1;
            }
        }
        return Arrays.copyOf(out, k);
    }

    /** f over each row of the marked axes, as a tensor of {@code kind}; {@code back} is the chain rule of one row. */
    static Tensor reduce(Tensor x, int[] dims, boolean keepDim, DType kind, Row f, RowBack back) {
        boolean[] marked = reduced(x.dim(), dims);
        Tensor rows = toLastAxis(x, marked);
        int along = rows.size(-1);
        int count = Shape.of(outSizes(x.shape(), marked, false)).count();
        double[] xs = Wide.of(rows);
        double[] y = new double[count];
        for (int r = 0; r < count; r++) {
            y[r] = f.apply(xs, r * along, along);
        }
        int rowCount = count;
        Tensor out = Tensor.result(y, kind, Shape.of(outSizes(x.shape(), marked, false)), new Tensor[] {rows}, g -> {
            double[] grad = new double[xs.length];
            for (int r = 0; r < rowCount; r++) {
                back.back(xs, r * along, along, y[r], g[r], grad);
            }
            return new double[][] {grad};
        });
        return keepDim ? out.reshape(outSizes(x.shape(), marked, true)) : out;
    }

    // ----- sums and means over several axes, composed of the one-axis ones

    static Tensor sum(Tensor x, int[] dims, boolean keepDim) {
        boolean[] marked = reduced(x.dim(), dims);
        Tensor y = toLastAxis(x, marked).sum(-1);
        return y.reshape(outSizes(x.shape(), marked, keepDim));
    }

    static Tensor mean(Tensor x, int[] dims, boolean keepDim) {
        boolean[] marked = reduced(x.dim(), dims);
        Tensor y = toLastAxis(x, marked).mean(-1);
        return y.reshape(outSizes(x.shape(), marked, keepDim));
    }

    /**
     * The spread: the sum of (x - mean)^2 divided by (n - correction); correction 1 is Bessel's, PyTorch's default
     * (PyTorch: {@code x.var(dims, correction=1, keepdim)}).
     */
    static Tensor var(Tensor x, int[] dims, double correction, boolean keepDim) {
        floatsOnly(x, "var and std");
        boolean[] marked = reduced(x.dim(), dims);
        Tensor rows = toLastAxis(x, marked);
        int n = rows.size(-1);
        Tensor centred = rows.sub(rows.mean(-1, true));
        Tensor y = centred.mul(centred).sum(-1).div(Math.max(0.0, n - correction));
        return y.reshape(outSizes(x.shape(), marked, keepDim));
    }

    static Tensor std(Tensor x, int[] dims, double correction, boolean keepDim) {
        return var(x, dims, correction, keepDim).sqrt();
    }

    /** log(sum(exp(x))), worked out without overflow: the biggest number is taken out first. */
    static Tensor logsumexp(Tensor x, int[] dims, boolean keepDim) {
        Tensor wide = x.dtype().isFloatingPoint() ? x : x.to(DType.FLOAT32);
        boolean[] marked = reduced(x.dim(), dims);
        Tensor rows = toLastAxis(wide, marked);
        Tensor top = reduce(rows.detach(), new int[] {-1}, true, rows.dtype(), (xs, from, n) -> {
            double best = Double.NEGATIVE_INFINITY;
            for (int i = from; i < from + n; i++) {
                best = Math.max(best, xs[i]);
            }
            return Double.isInfinite(best) ? 0.0 : best;  // a row of -inf (or inf) gives -inf (or inf), not NaN
        }, NONE);
        Tensor y = rows.sub(top).exp().sum(-1, true).log().add(top).sum(-1);
        return y.reshape(outSizes(x.shape(), marked, keepDim));
    }

    // ----- kernels

    /** The product of each row; the gradient of one number is the product of the others (also next to a 0). */
    static Tensor prod(Tensor x, int[] dims, boolean keepDim) {
        return reduce(x, dims, keepDim, x.dtype().orInt(), (xs, from, n) -> {
            double p = 1.0;
            for (int i = from; i < from + n; i++) {
                p *= xs[i];
            }
            return p;
        }, (xs, from, n, y, g, back) -> {
            double left = 1.0;
            double[] right = new double[n + 1];
            right[n] = 1.0;
            for (int i = n - 1; i >= 0; i--) {
                right[i] = right[i + 1] * xs[from + i];
            }
            for (int i = 0; i < n; i++) {
                back[from + i] += g * left * right[i + 1];
                left *= xs[from + i];
            }
        });
    }

    /** Whether every number (all) or any number (any) is not 0; a BOOL result. */
    static Tensor all(Tensor x, int[] dims, boolean keepDim, boolean every) {
        return reduce(x, dims, keepDim, DType.BOOL, (xs, from, n) -> {
            for (int i = from; i < from + n; i++) {
                if ((xs[i] != 0) != every) {
                    return every ? 0.0 : 1.0;
                }
            }
            return every ? 1.0 : 0.0;
        }, NONE);
    }

    /** The count of numbers that are not 0, as INT64 (PyTorch: {@code torch.count_nonzero}). */
    static Tensor countNonzero(Tensor x, int[] dims) {
        return reduce(x, dims, false, DType.INT64, (xs, from, n) -> {
            int count = 0;
            for (int i = from; i < from + n; i++) {
                count += xs[i] != 0 ? 1 : 0;
            }
            return count;
        }, NONE);
    }

    /**
     * The biggest (or smallest) number of each row; a NaN wins. The gradient is shared evenly between the numbers
     * that tie for it (PyTorch: {@code amax}, {@code amin}, and {@code max()}, {@code min()} of everything).
     */
    static Tensor amax(Tensor x, int[] dims, boolean keepDim, boolean biggest) {
        String name = biggest ? "amax" : "amin";
        if (x.numel() == 0) {
            throw new IllegalStateException(name + " of a tensor with no numbers");
        }
        return reduce(x, dims, keepDim, x.dtype(), (xs, from, n) -> {
            double best = xs[from];
            for (int i = from; i < from + n; i++) {
                if (Double.isNaN(xs[i])) {
                    return Double.NaN;
                }
                best = biggest ? Math.max(best, xs[i]) : Math.min(best, xs[i]);
            }
            return best;
        }, (xs, from, n, y, g, back) -> {
            int ties = 0;
            for (int i = from; i < from + n; i++) {
                ties += same(xs[i], y) ? 1 : 0;
            }
            for (int i = from; i < from + n; i++) {
                back[i] += same(xs[i], y) ? g / ties : 0.0;
            }
        });
    }

    private static boolean same(double a, double b) {
        return a == b || (Double.isNaN(a) && Double.isNaN(b));
    }

    /**
     * The vector norm of each row: (sum |x|^p)^(1/p); p = infinity is the biggest |x|, minus infinity the smallest,
     * 0 the count of numbers that are not 0 (PyTorch: {@code torch.linalg.vector_norm(x, ord, dims, keepdim)}).
     * Where the norm is 0 the gradient is 0, as in PyTorch.
     */
    static Tensor norm(Tensor x, double p, int[] dims, boolean keepDim) {
        floatsOnly(x, "norm");
        return reduce(x, dims, keepDim, x.dtype(), (xs, from, n) -> {
            if (p == Double.POSITIVE_INFINITY || p == Double.NEGATIVE_INFINITY) {
                double best = p > 0 ? 0.0 : Double.POSITIVE_INFINITY;
                for (int i = from; i < from + n; i++) {
                    best = p > 0 ? Math.max(best, Math.abs(xs[i])) : Math.min(best, Math.abs(xs[i]));
                }
                return best;
            }
            double total = 0.0;
            for (int i = from; i < from + n; i++) {
                total += p == 0 ? (xs[i] != 0 ? 1 : 0) : p == 1 ? Math.abs(xs[i]) : p == 2 ? xs[i] * xs[i]
                    : Math.pow(Math.abs(xs[i]), p);
            }
            return p == 0 || p == 1 ? total : p == 2 ? Math.sqrt(total) : Math.pow(total, 1.0 / p);
        }, (xs, from, n, y, g, back) -> {
            if (p == 0) {
                return;
            }
            if (Double.isInfinite(p)) {
                int ties = 0;
                for (int i = from; i < from + n; i++) {
                    ties += Math.abs(xs[i]) == y ? 1 : 0;
                }
                for (int i = from; i < from + n; i++) {
                    back[i] += Math.abs(xs[i]) == y ? g * Math.signum(xs[i]) / ties : 0.0;
                }
                return;
            }
            for (int i = from; i < from + n; i++) {
                double v = xs[i];
                double slope;
                if (p == 1) {
                    slope = Math.signum(v);
                } else if (y == 0) {
                    slope = 0.0;
                } else if (p == 2) {
                    slope = v / y;
                } else {
                    slope = Math.signum(v) * Math.pow(Math.abs(v), p - 1) / Math.pow(y, p - 1);
                }
                back[i] += g * slope;
            }
        });
    }

    // ----- along an axis: the result has the shape of x

    /** f on each row of an axis, in place in a copy: the kernel of the running sums and products. */
    interface Scan {
        void apply(double[] xs, double[] ys, int from, int n);
    }

    /** The gradient of one row: g and the row's numbers and results in, the row's gradient added into back. */
    interface ScanBack {
        void back(double[] g, double[] xs, double[] ys, int from, int n, double[] back);
    }

    static Tensor scan(Tensor x, int dim, DType kind, Scan f, ScanBack rule) {
        int rank = Math.max(x.dim(), 1);
        int at = ShapeOps.axis(dim, rank);
        Tensor rows = x.dim() == 0 ? x.reshape(1) : x.movedim(at, -1);
        int along = rows.size(-1);
        double[] xs = Wide.of(rows);
        double[] ys = new double[xs.length];
        for (int from = 0; from < xs.length; from += along) {
            f.apply(xs, ys, from, along);
        }
        Tensor out = Tensor.result(ys, kind, rows.shape(), new Tensor[] {rows}, g -> {
            double[] back = new double[xs.length];
            for (int from = 0; from < xs.length; from += along) {
                rule.back(g, xs, ys, from, along, back);
            }
            return new double[][] {back};
        });
        return x.dim() == 0 ? out.reshape(x.shape()) : out.movedim(-1, at);
    }

    /** The running sum along an axis (PyTorch: {@code torch.cumsum}); whole numbers and true/false give INT64. */
    static Tensor cumsum(Tensor x, int dim) {
        return scan(x, dim, x.dtype().orInt(), (xs, ys, from, n) -> {
            double total = 0.0;
            for (int i = from; i < from + n; i++) {
                total += xs[i];
                ys[i] = total;
            }
        }, (g, xs, ys, from, n, back) -> {
            double total = 0.0;
            for (int i = from + n - 1; i >= from; i--) {
                total += g[i];
                back[i] += total;
            }
        });
    }

    /**
     * The running product along an axis (PyTorch: {@code torch.cumprod}). The gradient of x[k] is the sum over
     * j >= k of g[j] times the product of x[0..j] without x[k]: worked out that way, so a 0 does no harm.
     */
    static Tensor cumprod(Tensor x, int dim) {
        return scan(x, dim, x.dtype().orInt(), (xs, ys, from, n) -> {
            double total = 1.0;
            for (int i = from; i < from + n; i++) {
                total *= xs[i];
                ys[i] = total;
            }
        }, (g, xs, ys, from, n, back) -> {
            for (int k = 0; k < n; k++) {
                double before = 1.0;
                for (int i = 0; i < k; i++) {
                    before *= xs[from + i];
                }
                double sum = 0.0;
                double after = 1.0;
                for (int j = k; j < n; j++) {
                    if (j > k) {
                        after *= xs[from + j];
                    }
                    sum += g[from + j] * before * after;
                }
                back[from + k] += sum;
            }
        });
    }

    // ----- places: max(dim) and min(dim) with their places, argmin, sort, topk

    /** The place of the biggest (or smallest) number in each row; a NaN wins; the first one on a tie. */
    static Tensor argBest(Tensor x, int[] dims, boolean keepDim, boolean biggest) {
        if (x.numel() == 0) {
            throw new IllegalStateException((biggest ? "argmax" : "argmin") + " of a tensor with no numbers");
        }
        return reduce(x.detach(), dims, keepDim, DType.INT64, (xs, from, n) -> {
            int best = from;
            for (int i = from; i < from + n; i++) {
                if (Double.isNaN(xs[best])) {
                    break;
                }
                if (Double.isNaN(xs[i]) || (biggest ? xs[i] > xs[best] : xs[i] < xs[best])) {
                    best = i;
                }
            }
            return best - from;
        }, NONE);
    }

    /**
     * The biggest (or smallest) number of each row along an axis and its place (PyTorch: {@code x.max(dim)},
     * {@code x.min(dim)}). The gradient goes to that one place.
     */
    static ValuesIndices best(Tensor x, int dim, boolean keepDim, boolean biggest) {
        if (x.dim() == 0) {
            ShapeOps.axis(dim, 1);
            return new ValuesIndices(x.reshape(x.shape()), Torch.scalar(0, DType.INT64));
        }
        Tensor places = argBest(x, new int[] {dim}, true, biggest);
        Tensor values = x.gather(dim, places);
        return keepDim ? new ValuesIndices(values, places)
            : new ValuesIndices(values.squeeze(dim), places.squeeze(dim));
    }

    /**
     * Each row along an axis in order, and where each number came from (PyTorch: {@code torch.sort(x, dim,
     * descending, stable=True)}). A NaN counts as bigger than every number, as in PyTorch; equal numbers keep their
     * order.
     */
    static ValuesIndices sort(Tensor x, int dim, boolean descending) {
        Tensor places = order(x, dim, descending, -1);
        return new ValuesIndices(x.dim() == 0 ? x.reshape(x.shape()) : x.gather(dim, places), places);
    }

    /** The k biggest (or smallest) numbers along an axis, in order, and their places (PyTorch: {@code torch.topk}). */
    static ValuesIndices topk(Tensor x, int k, int dim, boolean largest) {
        int n = x.dim() == 0 ? 1 : x.size(ShapeOps.axis(dim, x.dim()));
        if (k < 0 || k > n) {
            throw new IllegalArgumentException("topk: k = " + k + " is out of range for an axis of size " + n);
        }
        if (x.dtype() == DType.BOOL) {
            throw new IllegalArgumentException("topk does not take a true/false tensor, as in PyTorch");
        }
        Tensor places = order(x, dim, largest, k);
        return new ValuesIndices(x.dim() == 0 ? x.reshape(x.shape()) : x.gather(dim, places), places);
    }

    /** The places that put each row in order; only the first {@code keep} of them (all when -1). */
    private static Tensor order(Tensor x, int dim, boolean descending, int keep) {
        if (x.dim() == 0) {
            ShapeOps.axis(dim, 1);
            return Torch.scalar(0, DType.INT64);
        }
        int at = ShapeOps.axis(dim, x.dim());
        Tensor rows = x.detach().movedim(at, -1);
        int along = rows.size(-1);
        int kept = keep < 0 ? along : keep;
        double[] xs = Wide.of(rows);
        int count = along == 0 ? 0 : xs.length / along;
        double[] places = new double[count * kept];
        Integer[] row = new Integer[along];
        for (int r = 0; r < count; r++) {
            int from = r * along;
            for (int i = 0; i < along; i++) {
                row[i] = i;
            }
            Arrays.sort(row, (a, b) -> descending ? Double.compare(key(xs[from + b]), key(xs[from + a]))
                : Double.compare(key(xs[from + a]), key(xs[from + b])));
            for (int i = 0; i < kept; i++) {
                places[r * kept + i] = row[i];
            }
        }
        int[] sizes = rows.shape().sizesForReading().clone();
        sizes[sizes.length - 1] = kept;
        return Tensor.result(places, DType.INT64, Shape.of(sizes), new Tensor[0], g -> new double[0][])
            .movedim(-1, at);
    }

    /** A number as sorted: NaN after every other number (Double.compare puts it after infinity). */
    private static double key(double value) {
        return value == 0.0 ? 0.0 : value;  // -0.0 and 0.0 are equal here, as in PyTorch
    }

    private static void floatsOnly(Tensor x, String operation) {
        if (!x.dtype().isFloatingPoint()) {
            throw new IllegalArgumentException(operation + " needs floating-point numbers, as in PyTorch; this "
                                               + "tensor is " + x.dtype());
        }
    }
}
