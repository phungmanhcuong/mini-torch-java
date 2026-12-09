package minitorch;

import java.util.Arrays;

/**
 * "Broadcasting", as in PyTorch and NumPy, and moving axes around.
 *
 * <p>In x + b with x of shape (8, 576) and b of shape (576,), b is used for all 8 rows: shapes are lined up from the
 * right, and an axis of size 1 (or a missing axis on the left) is repeated to fit the other side. The gradient goes
 * the other way: b's gradient is the sum of the gradients of those 8 rows ({@link #reduce}).
 */
final class Broadcast {
    private Broadcast() {
    }

    /** The shape of a result of two broadcast shapes. */
    static int[] shape(int[] a, int[] b) {
        int[] out = new int[Math.max(a.length, b.length)];
        for (int i = 1; i <= out.length; i++) {
            int x = i <= a.length ? a[a.length - i] : 1;
            int y = i <= b.length ? b[b.length - i] : 1;
            if (x != y && x != 1 && y != 1) {
                throw new IllegalArgumentException("the shapes " + Arrays.toString(a) + " and " + Arrays.toString(b)
                                                   + " do not fit together");
            }
            out[out.length - i] = x == 1 ? y : x;
        }
        return out;
    }

    /** The steps (in numbers) to move one place along each axis of `out`, for an array of `shape` broadcast to it. */
    private static int[] steps(int[] shape, int[] out) {
        int[] steps = new int[out.length];
        int step = 1;
        for (int i = 1; i <= shape.length; i++) {
            int axis = out.length - i;
            steps[axis] = shape[shape.length - i] == 1 ? 0 : step;  // a repeated axis does not move
            step *= shape[shape.length - i];
        }
        return steps;
    }

    /**
     * Whether `shape` (not counting sizes of 1 in front) is the end of `out`, as (576) or (1, 576) is the end of
     * (8, 40, 576): broadcasting then repeats the whole array, nothing inside it.
     */
    private static boolean isEnd(int[] shape, int[] out) {
        int skip = 0;
        while (skip < shape.length && shape[skip] == 1) {
            skip++;
        }
        int real = shape.length - skip;
        if (real == 0 || real > out.length) {
            return false;
        }
        for (int i = 1; i <= real; i++) {
            if (shape[shape.length - i] != out[out.length - i]) {
                return false;
            }
        }
        return true;
    }

    /**
     * For each number of a tensor of shape `to`, the place of the number of shape `from` that broadcasting puts
     * there. `from` must fit `to`: each of its sizes is 1 or the size of `to`, lined up from the right.
     */
    static int[] sources(Shape from, Shape to) {
        int[] shape = from.sizesForReading();
        int[] out = to.sizesForReading();
        if (shape.length > out.length || !Arrays.equals(shape(shape, out), out)) {
            throw new IllegalArgumentException("the shape " + from + " cannot be repeated to fill " + to);
        }
        return walk(out, steps(shape, out), to.count());
    }

    /** The numbers of an array of `shape`, repeated to fill `out`. The array itself when the two shapes are equal. */
    static float[] expand(float[] data, Shape from, Shape to) {
        if (from.equals(to)) {
            return data;
        }
        int[] shape = from.sizesForReading();
        int[] out = to.sizesForReading();
        float[] full = new float[to.count()];
        if (data.length == 1) {
            Arrays.fill(full, data[0]);
            return full;
        }
        if (isEnd(shape, out)) {  // the usual case, a bias: the whole array again and again
            for (int at = 0; at < full.length; at += data.length) {
                System.arraycopy(data, 0, full, at, data.length);
            }
            return full;
        }
        int[] steps = steps(shape, out);
        int[] place = new int[out.length];
        int last = out.length - 1;
        int run = out[last];  // the last axis in one go: a run of numbers, or one number repeated
        int at = 0;
        for (int i = 0; i < full.length; i += run) {
            if (steps[last] == 0) {
                Arrays.fill(full, i, i + run, data[at]);
            } else {
                System.arraycopy(data, at, full, i, run);
            }
            for (int axis = last - 1; axis >= 0; axis--) {  // the next place, like an odometer
                place[axis]++;
                at += steps[axis];
                if (place[axis] < out[axis]) {
                    break;
                }
                at -= steps[axis] * place[axis];
                place[axis] = 0;
            }
        }
        return full;
    }

    /** The gradient of a broadcast array: the gradient of the result, added up over every repeat of each number. */
    static float[] reduce(float[] grad, Shape result, Shape wanted) {
        if (wanted.equals(result)) {
            return grad;
        }
        int[] out = result.sizesForReading();
        int[] shape = wanted.sizesForReading();
        double[] sums = new double[wanted.count()];
        if (sums.length == 1) {
            for (float value : grad) {
                sums[0] += value;
            }
        } else if (isEnd(shape, out)) {  // the usual case, a bias: one copy of the gradient after the other
            for (int at = 0; at < grad.length; at += sums.length) {
                for (int i = 0; i < sums.length; i++) {
                    sums[i] += grad[at + i];
                }
            }
        } else {
            int[] steps = steps(shape, out);
            int[] place = new int[out.length];
            int last = out.length - 1;
            int run = out[last];
            int to = 0;
            for (int i = 0; i < grad.length; i += run) {
                if (steps[last] == 0) {  // the whole run belongs to one number
                    double sum = 0;
                    for (int j = 0; j < run; j++) {
                        sum += grad[i + j];
                    }
                    sums[to] += sum;
                } else {
                    for (int j = 0; j < run; j++) {
                        sums[to + j] += grad[i + j];
                    }
                }
                for (int axis = last - 1; axis >= 0; axis--) {
                    place[axis]++;
                    to += steps[axis];
                    if (place[axis] < out[axis]) {
                        break;
                    }
                    to -= steps[axis] * place[axis];
                    place[axis] = 0;
                }
            }
        }
        float[] reduced = new float[sums.length];
        for (int i = 0; i < sums.length; i++) {
            reduced[i] = (float) sums[i];
        }
        return reduced;
    }

    /** For each number of a permuted tensor, its place in the input: axis i of the result is axis order[i]. */
    static int[] permuted(Shape of, int[] order) {
        int[] shape = of.sizesForReading();
        int[] inSteps = new int[shape.length];
        for (int i = shape.length - 1, step = 1; i >= 0; i--) {
            inSteps[i] = step;
            step *= shape[i];
        }
        int[] out = new int[shape.length];
        int[] steps = new int[shape.length];
        for (int i = 0; i < shape.length; i++) {
            out[i] = shape[order[i]];
            steps[i] = inSteps[order[i]];
        }
        return walk(out, steps, of.count());
    }

    /** The places visited when walking a tensor of shape `out` row after row, moving steps[axis] per step. */
    private static int[] walk(int[] out, int[] steps, int count) {
        int[] place = new int[out.length];
        int[] sources = new int[count];
        int at = 0;
        for (int i = 0; i < sources.length; i++) {
            sources[i] = at;
            for (int axis = out.length - 1; axis >= 0; axis--) {  // the next place, like an odometer
                place[axis]++;
                at += steps[axis];
                if (place[axis] < out[axis]) {
                    break;
                }
                at -= steps[axis] * place[axis];
                place[axis] = 0;
            }
        }
        return sources;
    }

    /** The numbers with their axes reordered: axis i of the result is axis order[i] of the input. */
    static float[] permute(float[] data, Shape of, int[] order) {
        int[] shape = of.sizesForReading();
        int[] inSteps = new int[shape.length];
        for (int i = shape.length - 1, step = 1; i >= 0; i--) {
            inSteps[i] = step;
            step *= shape[i];
        }
        int[] out = new int[shape.length];
        int[] steps = new int[shape.length];
        for (int i = 0; i < shape.length; i++) {
            out[i] = shape[order[i]];
            steps[i] = inSteps[order[i]];
        }
        float[] moved = new float[data.length];
        if (moved.length == 0) {
            return moved;
        }
        int last = out.length - 1;
        int run = last >= 0 ? out[last] : 1;  // the last axis in one loop
        int step = last >= 0 ? steps[last] : 0;
        // Each thread takes whole runs of the last axis; it first works out where its first run starts.
        Threads.parallelFor(moved.length / run, Math.max(1, Threads.PIECE / run), (first, end) -> {
            int[] place = new int[out.length];
            int from = 0;
            for (int axis = last - 1, rest = first; axis >= 0; axis--) {
                place[axis] = rest % out[axis];
                rest /= out[axis];
                from += place[axis] * steps[axis];
            }
            for (int runNumber = first; runNumber < end; runNumber++) {
                int i = runNumber * run;
                for (int r = 0; r < run; r++) {
                    moved[i + r] = data[from + r * step];
                }
                for (int axis = last - 1; axis >= 0; axis--) {
                    place[axis]++;
                    from += steps[axis];
                    if (place[axis] < out[axis]) {
                        break;
                    }
                    from -= steps[axis] * place[axis];
                    place[axis] = 0;
                }
            }
        });
        return moved;
    }
}
