package minitorch;

import java.util.Random;

/**
 * Making tensors: of any kind, counted, spaced, the identity table, alike in shape and kind to another, and random
 * (PyTorch: {@code torch.zeros(..., dtype=)}, {@code arange}, {@code linspace}, {@code eye}, {@code zeros_like},
 * {@code randint}, {@code normal}, {@code bernoulli}, {@code multinomial}). {@link Torch} hands out these.
 */
final class Creation {
    private Creation() {
    }

    /** Every number {@code value}, as {@code kind} (true for BOOL unless value is 0). */
    static Tensor full(Shape shape, double value, DType kind) {
        double[] values = new double[shape.count()];
        java.util.Arrays.fill(values, kind.cast(value));
        return Tensor.ofWide(values, kind, shape);
    }

    /**
     * start, start + step, ... up to (not including) end, as {@code kind}; the count is ceil((end - start) / step),
     * as in PyTorch.
     */
    static Tensor arange(double start, double end, double step, DType kind) {
        if (step == 0 || !Double.isFinite(start) || !Double.isFinite(end) || !Double.isFinite(step)) {
            throw new IllegalArgumentException("arange needs finite numbers and a step that is not 0");
        }
        if ((end - start) / step < 0) {
            throw new IllegalArgumentException("arange: the step " + step + " goes away from the end " + end);
        }
        int count = (int) Math.ceil((end - start) / step);
        double[] values = new double[count];
        for (int i = 0; i < count; i++) {
            values[i] = start + i * step;
        }
        return Tensor.result(values, kind, Shape.of(count), new Tensor[0], g -> new double[0][]);
    }

    /**
     * {@code steps} numbers evenly from start to end, both included. As PyTorch, the first half is counted up from
     * start and the second half down from end, so that both ends are exact.
     */
    static Tensor linspace(double start, double end, int steps, DType kind) {
        if (steps < 0) {
            throw new IllegalArgumentException("linspace needs a count of 0 or more; it is " + steps);
        }
        if (!kind.isFloatingPoint()) {
            throw new IllegalArgumentException("linspace here makes floating-point numbers only; asked: " + kind);
        }
        double[] values = new double[steps];
        double step = steps > 1 ? (end - start) / (steps - 1) : 0.0;
        for (int i = 0; i < steps; i++) {
            values[i] = i < steps / 2 ? start + step * i : end - step * (steps - 1 - i);
        }
        if (steps == 1) {
            values[0] = start;
        }
        return Tensor.ofWide(values, kind, Shape.of(steps));
    }

    /** base to the power of each of {@link #linspace}'s numbers. */
    static Tensor logspace(double start, double end, int steps, double base, DType kind) {
        double[] exponents = linspace(start, end, steps, DType.FLOAT64).toDoubleArray();
        for (int i = 0; i < exponents.length; i++) {
            exponents[i] = Math.pow(base, exponents[i]);
        }
        return Tensor.ofWide(exponents, kind, Shape.of(steps));
    }

    /** A table of n rows and m columns with 1 on the main diagonal and 0 elsewhere. */
    static Tensor eye(int n, int m, DType kind) {
        if (n < 0 || m < 0) {
            throw new IllegalArgumentException("eye needs sizes of 0 or more: " + n + ", " + m);
        }
        double[] values = new double[n * m];
        for (int i = 0; i < Math.min(n, m); i++) {
            values[i * m + i] = 1.0;
        }
        return Tensor.ofWide(values, kind, Shape.of(n, m));
    }

    // ----- random

    /** Evenly from 0 (included) to 1 (not included): a 32-bit draw for FLOAT32, a 64-bit one for FLOAT64. */
    static Tensor rand(Random random, Shape shape, DType kind) {
        floats(kind, "rand");
        double[] values = new double[shape.count()];
        for (int i = 0; i < values.length; i++) {
            values[i] = kind == DType.FLOAT32 ? random.nextFloat() : random.nextDouble();
        }
        return Tensor.ofWide(values, kind, shape);
    }

    /** From the bell curve with mean 0 and spread 1. */
    static Tensor randn(Random random, Shape shape, DType kind) {
        return normal(random, 0.0, 1.0, shape, kind);
    }

    static Tensor normal(Random random, double mean, double std, Shape shape, DType kind) {
        floats(kind, "randn and normal");
        if (!(std >= 0)) {
            throw new IllegalArgumentException("normal needs a spread of 0 or more; it is " + std);
        }
        double[] values = new double[shape.count()];
        for (int i = 0; i < values.length; i++) {
            values[i] = mean + std * random.nextGaussian();
        }
        return Tensor.ofWide(values, kind, shape);
    }

    /** Whole numbers evenly from low (included) to high (not included), as INT64 (PyTorch: {@code torch.randint}). */
    static Tensor randint(Random random, long low, long high, Shape shape) {
        if (high <= low) {
            throw new IllegalArgumentException("randint needs low < high: " + low + ", " + high);
        }
        long span = high - low;
        double[] values = new double[shape.count()];
        for (int i = 0; i < values.length; i++) {
            values[i] = low + (span <= Integer.MAX_VALUE ? random.nextInt((int) span) : Math.floorMod(random.nextLong(),
                                                                                                    span));
        }
        return Tensor.ofWide(values, DType.INT64, shape);
    }

    static int[] randperm(Random random, int n) {
        if (n < 0) {
            throw new IllegalArgumentException("randperm needs n of 0 or more; it is " + n);
        }
        int[] order = new int[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        for (int i = n - 1; i > 0; i--) {  // Fisher-Yates: every order is equally likely
            int j = random.nextInt(i + 1);
            int kept = order[i];
            order[i] = order[j];
            order[j] = kept;
        }
        return order;
    }

    /** 1 with probability p, 0 otherwise, for each number p of a floating-point tensor; the kind stays. */
    static Tensor bernoulli(Random random, Tensor p) {
        floats(p.dtype(), "bernoulli");
        double[] ps = p.toDoubleArray();
        double[] values = new double[ps.length];
        for (int i = 0; i < ps.length; i++) {
            if (!(ps[i] >= 0 && ps[i] <= 1)) {
                throw new IllegalArgumentException("bernoulli needs probabilities from 0 to 1; one is " + ps[i]);
            }
            values[i] = random.nextDouble() < ps[i] ? 1.0 : 0.0;
        }
        return Tensor.ofWide(values, p.dtype(), p.shape());
    }

    /**
     * {@code n} places drawn from each row of weights (one axis, or a table of rows), with chances in proportion to
     * the weights; without replacement a place is drawn at most once (PyTorch: {@code torch.multinomial}). INT64.
     */
    /** {@link Generator#randint(long, long, int)} as an INT64 tensor of this shape: PyTorch's numbers for the seed. */
    static Tensor randint(Generator g, long low, long high, Shape shape) {
        long[] drawn = g.randint(low, high, shape.count());
        double[] values = new double[drawn.length];
        for (int i = 0; i < drawn.length; i++) {
            values[i] = drawn[i];
        }
        return Tensor.ofWide(values, DType.INT64, shape);
    }

    /** Each row through {@link Generator#multinomial}, one row after the other, as PyTorch does. */
    static Tensor multinomial(Generator g, Tensor weights, int n, boolean replacement) {
        if (weights.dim() != 1 && weights.dim() != 2) {
            throw new IllegalArgumentException("multinomial needs weights of 1 or 2 axes; these have " + weights.dim());
        }
        floats(weights.dtype(), "multinomial");
        int along = weights.size(-1);
        int rows = weights.dim() == 1 ? 1 : weights.size(0);
        double[] ws = weights.toDoubleArray();
        double[] out = new double[rows * n];
        for (int r = 0; r < rows; r++) {
            int[] picks = g.multinomial(java.util.Arrays.copyOfRange(ws, r * along, (r + 1) * along), n, replacement);
            for (int k = 0; k < n; k++) {
                out[r * n + k] = picks[k];
            }
        }
        return Tensor.ofWide(out, DType.INT64, weights.dim() == 1 ? Shape.of(n) : Shape.of(rows, n));
    }

    static Tensor multinomial(Random random, Tensor weights, int n, boolean replacement) {
        if (weights.dim() != 1 && weights.dim() != 2) {
            throw new IllegalArgumentException("multinomial needs weights of 1 or 2 axes; these have " + weights.dim());
        }
        floats(weights.dtype(), "multinomial");
        int along = weights.size(-1);
        int rows = weights.dim() == 1 ? 1 : weights.size(0);
        double[] ws = weights.toDoubleArray();
        double[] out = new double[rows * n];
        for (int r = 0; r < rows; r++) {
            double[] row = java.util.Arrays.copyOfRange(ws, r * along, (r + 1) * along);
            int positive = 0;
            for (double w : row) {
                if (!(w >= 0) || Double.isInfinite(w)) {
                    throw new IllegalArgumentException("multinomial needs finite weights of 0 or more; one is " + w);
                }
                positive += w > 0 ? 1 : 0;
            }
            if (positive == 0 || (!replacement && n > positive)) {
                throw new IllegalArgumentException("multinomial: " + positive + " places have a chance, " + n
                                                   + " asked" + (replacement ? "" : " without replacement"));
            }
            for (int k = 0; k < n; k++) {
                int pick = draw(random, row);
                out[r * n + k] = pick;
                if (!replacement) {
                    row[pick] = 0.0;
                }
            }
        }
        return Tensor.ofWide(out, DType.INT64, weights.dim() == 1 ? Shape.of(n) : Shape.of(rows, n));
    }

    private static int draw(Random random, double[] row) {
        double total = 0.0;
        for (double w : row) {
            total += w;
        }
        double target = random.nextDouble() * total;
        int last = 0;
        for (int i = 0; i < row.length; i++) {
            if (row[i] > 0) {
                last = i;
                target -= row[i];
                if (target < 0) {
                    return i;
                }
            }
        }
        return last;  // rounding left a sliver: the last place that has a chance
    }

    private static void floats(DType kind, String operation) {
        if (!kind.isFloatingPoint()) {
            throw new IllegalArgumentException(operation + " makes floating-point numbers, as in PyTorch; asked: "
                                               + kind);
        }
    }
}
