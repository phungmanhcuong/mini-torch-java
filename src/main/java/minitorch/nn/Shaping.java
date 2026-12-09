package minitorch.nn;

import java.util.Arrays;

import minitorch.Shape;
import minitorch.Tensor;

/** Padding, one-hot rows and scaling to length 1; {@link Functional} has the public entry points. */
final class Shaping {
    private Shaping() {
    }

    /**
     * A tensor whose every number is one number of x, or a fixed number: {@code map} says, for each place of the
     * result, which place of x it reads (-1: the fixed number). On the way back each place of x collects the
     * gradients of all the places that read it.
     */
    static Tensor take(Tensor x, int[] map, Shape shape, float fill) {
        float[] in = x.data();
        float[] out = new float[map.length];
        for (int i = 0; i < out.length; i++) {
            out[i] = map[i] < 0 ? fill : in[map[i]];
        }
        return Tensor.result(out, shape, new Tensor[] {x}, g -> {
            float[] back = new float[in.length];
            for (int i = 0; i < g.length; i++) {
                if (map[i] >= 0) {
                    back[map[i]] += g[i];
                }
            }
            return new float[][] {back};
        });
    }

    static Tensor pad(Tensor x, int[] pad, String mode, double value) {
        int rank = x.dim();
        if (pad.length % 2 != 0 || pad.length / 2 > rank) {
            throw new IllegalArgumentException("pad needs (before, after) pairs for at most " + rank + " axes; got "
                                               + Arrays.toString(pad));
        }
        int[] sizes = x.shape().sizes();
        int[] map = {0};
        for (int axis = 0; axis < rank; axis++) {
            int pair = rank - 1 - axis;  // the first pair belongs to the last axis, as in PyTorch
            boolean padded = pair < pad.length / 2;
            int[] source = sources(sizes[axis], padded ? pad[2 * pair] : 0, padded ? pad[2 * pair + 1] : 0, mode);
            int[] next = new int[map.length * source.length];
            for (int j = 0; j < map.length; j++) {
                for (int o = 0; o < source.length; o++) {
                    next[j * source.length + o] = map[j] < 0 || source[o] < 0 ? -1 : map[j] * sizes[axis] + source[o];
                }
            }
            map = next;
            sizes[axis] = source.length;
        }
        return take(x, map, Shape.of(sizes), (float) value);
    }

    /** For each place along one padded axis, the place of the input it shows; -1 for the fixed number. */
    private static int[] sources(int size, int before, int after, String mode) {
        boolean constant = mode.equals("constant");
        int most = mode.equals("reflect") ? size - 1 : size;
        if (!constant && !mode.equals("replicate") && !mode.equals("reflect") && !mode.equals("circular")) {
            throw new IllegalArgumentException("pad knows the modes constant, reflect, replicate and circular; got \""
                                               + mode + "\"");
        }
        if (!constant && (before < 0 || after < 0 || size == 0
                          || (!mode.equals("replicate") && (before > most || after > most)))) {
            throw new IllegalArgumentException("the padding (" + before + ", " + after + ") is too big for the mode \""
                                               + mode + "\" on an axis of size " + size + ", or negative");
        }
        if (size + before + after < 0) {
            throw new IllegalArgumentException("the padding (" + before + ", " + after + ") cuts away more than the "
                                               + size + " numbers of the axis");
        }
        int[] source = new int[size + before + after];
        for (int o = 0; o < source.length; o++) {
            int i = o - before;
            boolean inside = i >= 0 && i < size;
            if (inside || mode.equals("circular")) {
                source[o] = Math.floorMod(i, Math.max(1, size));
            } else if (constant) {
                source[o] = -1;
            } else if (mode.equals("replicate")) {
                source[o] = i < 0 ? 0 : size - 1;
            } else {
                source[o] = i < 0 ? -i : 2 * (size - 1) - i;  // reflect: the edge itself is not repeated
            }
        }
        return source;
    }

    static Tensor oneHot(int[] ids, int[] idsShape, int numClasses) {
        if (Shape.of(idsShape).count() != ids.length) {
            throw new IllegalArgumentException("the shape " + Shape.of(idsShape) + " does not hold " + ids.length
                                               + " ids");
        }
        int classes = numClasses;
        if (classes == -1) {  // as many classes as the ids need, as in PyTorch
            classes = Arrays.stream(ids).max().orElse(-1) + 1;
        }
        int[] shape = Arrays.copyOf(idsShape, idsShape.length + 1);
        shape[idsShape.length] = classes;
        float[] rows = new float[ids.length * classes];
        for (int i = 0; i < ids.length; i++) {
            if (ids[i] < 0 || ids[i] >= classes) {
                throw new IndexOutOfBoundsException("the id " + ids[i] + ", but there are " + classes + " classes");
            }
            rows[i * classes + ids[i]] = 1f;
        }
        return new Tensor(rows, shape);
    }

    /**
     * Along one axis: x / max(n, eps), with n = (sum of |x|^p)^(1/p), the length of the line. The gradient of a
     * line is g / d - sign(x) * |x|^(p-1) * sum(g * x) / (d^2 * n^(p-1)) with d the divisor; where the length is
     * below eps the divisor is fixed, and only g / d is left.
     */
    static Tensor normalize(Tensor x, double p, int dim, double eps) {
        if (!(p > 0)) {
            throw new IllegalArgumentException("normalize needs p > 0, got " + p);
        }
        int at = x.shape().axis(dim);
        int[] sizes = x.shape().sizes();
        int along = sizes[at];
        int inner = 1;
        for (int axis = at + 1; axis < sizes.length; axis++) {
            inner *= sizes[axis];
        }
        int step = inner;
        int lines = along == 0 ? 0 : x.numel() / along;
        float[] in = x.data();
        float[] out = new float[in.length];
        double[] lengths = new double[lines];
        for (int line = 0; line < lines; line++) {
            int first = line / step * along * step + line % step;
            double total = 0;
            for (int k = 0; k < along; k++) {
                total += Math.pow(Math.abs(in[first + k * step]), p);
            }
            lengths[line] = Math.pow(total, 1.0 / p);
            double divisor = Math.max(lengths[line], eps);
            for (int k = 0; k < along; k++) {
                out[first + k * step] = (float) (in[first + k * step] / divisor);
            }
        }
        return Tensor.result(out, x.shape(), new Tensor[] {x}, g -> {
            float[] back = new float[in.length];
            for (int line = 0; line < lines; line++) {
                int first = line / step * along * step + line % step;
                double divisor = Math.max(lengths[line], eps);
                double dot = 0;
                for (int k = 0; k < along; k++) {
                    dot += (double) g[first + k * step] * in[first + k * step];
                }
                double pull = lengths[line] > eps ? dot / (divisor * divisor * Math.pow(lengths[line], p - 1)) : 0.0;
                for (int k = 0; k < along; k++) {
                    double v = in[first + k * step];
                    double own = pull == 0.0 ? 0.0 : pull * Math.signum(v) * Math.pow(Math.abs(v), p - 1);
                    back[first + k * step] = (float) (g[first + k * step] / divisor - own);
                }
            }
            return new float[][] {back};
        });
    }

    /** The rows of the table for these ids; the row {@code paddingIdx} is read like any other but gets no gradient. */
    static Tensor embedding(int[] ids, int[] idsShape, Tensor table, int paddingIdx) {
        if (Shape.of(idsShape).count() != ids.length || table.dim() != 2) {
            throw new IllegalArgumentException("an embedding needs a table with two axes and ids that fill their "
                                               + "shape; got " + table.shape() + " and " + ids.length + " ids for "
                                               + Shape.of(idsShape));
        }
        int rows = table.size(0);
        int width = table.size(1);
        int[] picks = ids.clone();
        float[] in = table.data();
        float[] out = new float[picks.length * width];
        for (int i = 0; i < picks.length; i++) {
            if (picks[i] < 0 || picks[i] >= rows) {
                throw new IndexOutOfBoundsException("the id " + picks[i] + ", but the table has " + rows + " rows");
            }
            System.arraycopy(in, picks[i] * width, out, i * width, width);
        }
        int[] shape = Arrays.copyOf(idsShape, idsShape.length + 1);
        shape[idsShape.length] = width;
        return Tensor.result(out, Shape.of(shape), new Tensor[] {table}, g -> {
            float[] back = new float[in.length];
            for (int i = 0; i < picks.length; i++) {
                for (int c = 0; picks[i] != paddingIdx && c < width; c++) {
                    back[picks[i] * width + c] += g[i * width + c];
                }
            }
            return new float[][] {back};
        });
    }

    /** x1 A x2 + b for every output: the weight has the shape (out, in1, in2). */
    static Tensor bilinear(Tensor first, Tensor second, Tensor weight, Tensor bias) {
        if (weight.dim() != 3 || first.dim() == 0 || second.dim() == 0 || first.size(-1) != weight.size(1)
            || second.size(-1) != weight.size(2) || first.numel() / Math.max(1, weight.size(1))
            != second.numel() / Math.max(1, weight.size(2))) {
            throw new IllegalArgumentException("a Bilinear layer with a weight of shape " + weight.shape()
                                               + " got the shapes " + first.shape() + " and " + second.shape());
        }
        int out = weight.size(0);
        Tensor a = first.reshape(-1, weight.size(1));    // (rows, in1)
        Tensor b = second.reshape(-1, weight.size(2));   // (rows, in2)
        // (out, in1, in2) times (in2, rows) is (out, in1, rows): for each output and row, A times x2
        Tensor right = weight.matmul(b.t());
        // times x1 number by number and added up over in1: (out, rows), turned to (rows, out)
        Tensor result = right.mul(a.t()).sum(1).t();
        if (bias != null) {
            result = result.add(bias);
        }
        int[] shape = first.shape().sizes();
        shape[shape.length - 1] = out;
        return result.reshape(shape);
    }

    /**
     * Channels in groups: each group of each item has its mean taken off and is divided by its spread; then every
     * channel is scaled and shifted by its own weight and bias (either may be null).
     */
    static Tensor groupNorm(Tensor x, int groups, Tensor weight, Tensor bias, double eps) {
        if (x.dim() < 2 || groups < 1 || x.size(1) % groups != 0) {
            throw new IllegalArgumentException("groupNorm with " + groups + " groups needs the shape (batch, channels, "
                                               + "...) with the channels a multiple of the groups; got " + x.shape());
        }
        Tensor grouped = x.reshape(x.size(0), groups, -1);
        Tensor centered = grouped.sub(grouped.mean(2, true));
        Tensor variance = centered.mul(centered).mean(2, true);
        Tensor normed = centered.div(variance.add(eps).sqrt()).reshape(x.shape());
        int[] perChannel = new int[x.dim()];
        Arrays.fill(perChannel, 1);
        perChannel[1] = x.size(1);
        if (weight != null) {
            normed = normed.mul(weight.reshape(perChannel));
        }
        return bias == null ? normed : normed.add(bias.reshape(perChannel));
    }
}
