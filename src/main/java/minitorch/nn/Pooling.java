package minitorch.nn;

import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Threads;

/**
 * Max, average and adaptive average pooling on images (batch, channels, height, width); {@link Functional} has the
 * public entry points, and the 1-D ones are images one pixel high.
 */
final class Pooling {
    private Pooling() {
    }

    /** The settings of one pooling: per side (height, width) the kernel, stride, padding and dilation. */
    record Settings(int[] kernel, int[] stride, int[] padding, int[] dilation, boolean ceilMode) {
        Settings {
            for (int axis = 0; axis < 2; axis++) {
                if (kernel[axis] < 1 || stride[axis] < 1 || padding[axis] < 0 || dilation[axis] < 1) {
                    throw new IllegalArgumentException("the kernel, the stride and the dilation must be at least 1, "
                                                       + "the padding at least 0");
                }
                if (padding[axis] * 2 > kernel[axis]) {
                    throw new IllegalArgumentException("the padding can be at most half the kernel size, as in "
                                                       + "PyTorch; got " + padding[axis] + " for " + kernel[axis]);
                }
            }
        }

        /**
         * The number of places along a side: (size + 2 * padding - reach) / stride + 1, rounded down, or up in ceil
         * mode; in ceil mode a last window that would start in the right padding is dropped, as in PyTorch.
         */
        int places(int axis, int size) {
            int room = size + 2 * padding[axis] - dilation[axis] * (kernel[axis] - 1) - 1;
            if (room < 0) {
                throw new IllegalArgumentException("a pooling window of " + kernel[axis] + " does not fit in " + size
                                                   + " with padding " + padding[axis]);
            }
            int places = (ceilMode ? (room + stride[axis] - 1) / stride[axis] : room / stride[axis]) + 1;
            if (ceilMode && (places - 1) * stride[axis] >= size + padding[axis]) {
                places--;
            }
            return places;
        }
    }

    /** One output place: work it out from plane p, row oy, column ox. */
    private interface Place {
        void at(int p, int oy, int ox, int to);
    }

    private static void everyPlace(int planes, int pixels, int outHeight, int outWidth, Place place) {
        Threads.parallelFor(planes, Math.max(1, Threads.PIECE / Math.max(1, pixels)), (start, end) -> {
            for (int p = start; p < end; p++) {
                for (int oy = 0; oy < outHeight; oy++) {
                    for (int ox = 0; ox < outWidth; ox++) {
                        place.at(p, oy, ox, (p * outHeight + oy) * outWidth + ox);
                    }
                }
            }
        });
    }

    /**
     * The biggest number under each window. The padding counts as "smaller than everything". Going back, the
     * gradient of each output goes to the one number that was the biggest (the first one on a tie). A NaN under a
     * window counts as the biggest, as in PyTorch.
     */
    static Tensor max(Tensor x, Settings s) {
        Convolution.image(x, "maxPool2d");
        int height = x.size(2);
        int width = x.size(3);
        int outHeight = s.places(0, height);
        int outWidth = s.places(1, width);
        float[] in = x.data();
        int planes = x.size(0) * x.size(1);
        float[] best = new float[planes * outHeight * outWidth];
        int[] places = new int[best.length];
        everyPlace(planes, height * width, outHeight, outWidth, (p, oy, ox, to) -> {
            int at = -1;
            for (int i = 0; i < s.kernel()[0]; i++) {
                int y = oy * s.stride()[0] - s.padding()[0] + i * s.dilation()[0];
                for (int j = 0; y >= 0 && y < height && j < s.kernel()[1]; j++) {
                    int col = ox * s.stride()[1] - s.padding()[1] + j * s.dilation()[1];
                    if (col < 0 || col >= width) {
                        continue;
                    }
                    int here = (p * height + y) * width + col;
                    if (at < 0 || in[here] > in[at] || (Float.isNaN(in[here]) && !Float.isNaN(in[at]))) {
                        at = here;
                    }
                }
            }
            if (at < 0) {
                throw new IllegalArgumentException("a pooling window lies in the padding only");
            }
            places[to] = at;
            best[to] = in[at];
        });
        return Tensor.result(best, Shape.of(x.size(0), x.size(1), outHeight, outWidth), new Tensor[] {x}, g -> {
            float[] back = new float[in.length];
            for (int i = 0; i < g.length; i++) {
                back[places[i]] += g[i];
            }
            return new float[][] {back};
        });
    }

    /**
     * The mean of each window. With {@code countIncludePad} the padding counts as zeros in the mean, as PyTorch's
     * default; in ceil mode a window that sticks out past the padding counts only up to the padding's end.
     */
    static Tensor average(Tensor x, Settings s, boolean countIncludePad) {
        Convolution.image(x, "avgPool2d");
        int height = x.size(2);
        int width = x.size(3);
        int outHeight = s.places(0, height);
        int outWidth = s.places(1, width);
        int[][] rows = spans(outHeight, height, s, 0, countIncludePad);
        int[][] columns = spans(outWidth, width, s, 1, countIncludePad);
        return windows(x, outHeight, outWidth, rows, columns);
    }

    /**
     * The mean over windows that split each side into the asked number of parts: part i of n over a side of size
     * L runs from floor(i * L / n) to ceil((i + 1) * L / n), as in PyTorch.
     */
    static Tensor adaptiveAverage(Tensor x, int[] outSize) {
        Convolution.image(x, "adaptiveAvgPool2d");
        if (outSize[0] < 1 || outSize[1] < 1) {
            throw new IllegalArgumentException("adaptive pooling needs an output of at least one place");
        }
        return windows(x, outSize[0], outSize[1], adaptiveSpans(outSize[0], x.size(2)),
                       adaptiveSpans(outSize[1], x.size(3)));
    }

    private static int[][] adaptiveSpans(int places, int size) {
        int[][] spans = new int[places][];
        for (int o = 0; o < places; o++) {
            int start = (int) ((long) o * size / places);
            int end = (int) (((long) (o + 1) * size + places - 1) / places);
            spans[o] = new int[] {start, end, end - start};
        }
        return spans;
    }

    /** Per place along one side: the first and one-past-last pixel inside the image, and the count for the mean. */
    private static int[][] spans(int places, int size, Settings s, int axis, boolean countIncludePad) {
        int[][] spans = new int[places][];
        for (int o = 0; o < places; o++) {
            int start = o * s.stride()[axis] - s.padding()[axis];
            int end = Math.min(start + s.kernel()[axis], size + s.padding()[axis]);
            int counted = end - start;
            start = Math.max(start, 0);
            end = Math.min(end, size);
            spans[o] = new int[] {start, end, countIncludePad ? counted : end - start};
        }
        return spans;
    }

    /** The mean over each window: rows[oy] by columns[ox], each a span (start, end, count). */
    private static Tensor windows(Tensor x, int outHeight, int outWidth, int[][] rows, int[][] columns) {
        int height = x.size(2);
        int width = x.size(3);
        float[] in = x.data();
        int planes = x.size(0) * x.size(1);
        float[] out = new float[planes * outHeight * outWidth];
        everyPlace(planes, height * width, outHeight, outWidth, (p, oy, ox, to) -> {
            int[] r = rows[oy];
            int[] c = columns[ox];
            double total = 0;
            for (int y = r[0]; y < r[1]; y++) {
                for (int col = c[0]; col < c[1]; col++) {
                    total += in[(p * height + y) * width + col];
                }
            }
            out[to] = (float) (total / ((double) r[2] * c[2]));
        });
        return Tensor.result(out, Shape.of(x.size(0), x.size(1), outHeight, outWidth), new Tensor[] {x}, g -> {
            float[] back = new float[in.length];
            for (int p = 0; p < planes; p++) {
                for (int oy = 0; oy < outHeight; oy++) {
                    for (int ox = 0; ox < outWidth; ox++) {
                        int[] r = rows[oy];
                        int[] c = columns[ox];
                        float share = (float) (g[(p * outHeight + oy) * outWidth + ox] / ((double) r[2] * c[2]));
                        for (int y = r[0]; y < r[1]; y++) {
                            for (int col = c[0]; col < c[1]; col++) {
                                back[(p * height + y) * width + col] += share;
                            }
                        }
                    }
                }
            }
            return new float[][] {back};
        });
    }
}
