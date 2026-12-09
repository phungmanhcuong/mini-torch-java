package minitorch.nn;

import minitorch.Matrix;
import minitorch.Rows;
import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Threads;

/**
 * The convolutions on images (batch, channels, height, width); {@link Functional} has the public entry points, and
 * the 1-D ones are images one pixel high.
 *
 * <p>How: for each image, the numbers the window reads are laid out as a table, one row per weight of a filter and
 * one column per place the window stops at; the filters times that table are all the sums at once, as one matrix
 * product per group of channels (PyTorch does the same). The transposed convolution runs the same steps the other
 * way round: the filters, turned, times the input give the table, and each number of the table is added to the
 * place of the output it stands for.
 */
final class Convolution {
    private Convolution() {
    }

    /** The settings of one convolution: per side (height, width) the kernel, stride, padding and dilation. */
    record Settings(int[] kernel, int[] stride, int[] padding, int[] dilation, int groups) {
        Settings {
            for (int axis = 0; axis < 2; axis++) {
                if (kernel[axis] < 1 || stride[axis] < 1 || padding[axis] < 0 || dilation[axis] < 1) {
                    throw new IllegalArgumentException("the kernel, the stride and the dilation must be at least 1, "
                                                       + "the padding at least 0");
                }
            }
            if (groups < 1) {
                throw new IllegalArgumentException("a convolution needs at least one group; got " + groups);
            }
        }

        /** How far one window reaches along a side: dilation * (kernel - 1) + 1. */
        int reach(int axis) {
            return dilation[axis] * (kernel[axis] - 1) + 1;
        }

        /** The number of places along a side: floor((size + 2 * padding - reach) / stride) + 1. */
        int places(int axis, int size) {
            int room = size + 2 * padding[axis] - reach(axis);
            if (room < 0) {
                throw new IllegalArgumentException("a window that reaches " + reach(axis) + " does not fit in " + size
                                                   + " with padding " + padding[axis]);
            }
            return room / stride[axis] + 1;
        }
    }

    /** One pair (height, width) from one number, or from one pair. */
    static int[] pair(int... sides) {
        if (sides.length == 1) {
            return new int[] {sides[0], sides[0]};
        }
        if (sides.length != 2) {
            throw new IllegalArgumentException("a size for an image is one number or two (height, width); got "
                                               + sides.length);
        }
        return sides.clone();
    }

    static Tensor convolve(Tensor x, Tensor weight, Tensor bias, Settings s) {
        image(x, "conv2d");
        if (weight.dim() != 4 || x.size(1) != weight.size(1) * s.groups() || weight.size(0) % s.groups() != 0) {
            throw new IllegalArgumentException("a convolution with the weight " + weight.shape() + " in "
                                               + s.groups() + " groups got the shape " + x.shape());
        }
        int outChannels = weight.size(0);
        checkBias(bias, outChannels);
        int batch = x.size(0);
        int channels = x.size(1);
        int outHeight = s.places(0, x.size(2));
        int outWidth = s.places(1, x.size(3));
        int places = outHeight * outWidth;
        int groups = s.groups();
        int outPerGroup = outChannels / groups;
        int rowLength = channels * s.kernel()[0] * s.kernel()[1];
        int groupRow = rowLength / groups;  // the weights of one filter
        Windows windows = new Windows(channels, x.size(2), x.size(3), s, outHeight, outWidth);
        float[] in = x.data();
        float[] w = weight.data();
        float[] columns = new float[batch * rowLength * places];
        float[] out = new float[batch * outChannels * places];
        images(batch, image -> {
            int table = image * rowLength * places;
            windows.copy(in, image, columns, table);
            for (int gr = 0; gr < groups; gr++) {
                Matrix.part(w, gr * outPerGroup * groupRow, outPerGroup, groupRow)
                    .timesInto(Matrix.part(columns, table + gr * groupRow * places, groupRow, places), out,
                               (image * outChannels + gr * outPerGroup) * places, true);
            }
            addBias(out, bias, image, outChannels, places);
        });
        boolean forX = x.requiresGrad();
        boolean forWeight = weight.requiresGrad();
        Tensor[] parents = bias == null ? new Tensor[] {x, weight} : new Tensor[] {x, weight, bias};
        return Tensor.result(out, Shape.of(batch, outChannels, outHeight, outWidth), parents, g -> {
            float[] gx = forX ? new float[in.length] : null;
            float[][] perImage = new float[batch][];
            images(batch, image -> {
                int table = image * rowLength * places;
                float[] gColumns = forX ? new float[rowLength * places] : null;
                if (forWeight) {
                    perImage[image] = new float[w.length];
                }
                for (int gr = 0; gr < groups; gr++) {
                    Matrix gImage = Matrix.part(g, (image * outChannels + gr * outPerGroup) * places, outPerGroup,
                                                places);
                    if (forWeight) {  // gradient of the filters: the result's gradient times the windows
                        gImage.timesInto(Matrix.part(columns, table + gr * groupRow * places, groupRow, places)
                                             .transpose(), perImage[image], gr * outPerGroup * groupRow, true);
                    }
                    if (forX) {  // gradient of the windows; each pixel then collects from all the windows it was in
                        Matrix.part(w, gr * outPerGroup * groupRow, outPerGroup, groupRow).transpose()
                            .timesInto(gImage, gColumns, gr * groupRow * places, true);
                    }
                }
                if (forX) {
                    windows.addBack(gColumns, gx, image);
                }
            });
            return grads(gx, forWeight ? sum(perImage, w.length) : null, bias, g, batch, outChannels, places);
        });
    }

    /**
     * The transposed convolution: weight (in channels, out channels / groups, kernel height, kernel width); each
     * input number spreads its kernel-sized patch, weighted, over the output. The output side is
     * (size - 1) * stride - 2 * padding + reach + outputPadding.
     */
    static Tensor convolveTransposed(Tensor x, Tensor weight, Tensor bias, Settings s, int[] outputPadding) {
        image(x, "convTranspose2d");
        int groups = s.groups();
        if (weight.dim() != 4 || x.size(1) != weight.size(0) || weight.size(0) % groups != 0) {
            throw new IllegalArgumentException("a transposed convolution with the weight " + weight.shape() + " in "
                                               + groups + " groups got the shape " + x.shape());
        }
        for (int axis = 0; axis < 2; axis++) {
            if (outputPadding[axis] < 0
                || (outputPadding[axis] >= s.stride()[axis] && outputPadding[axis] >= s.dilation()[axis])) {
                throw new IllegalArgumentException("the output padding must be smaller than the stride or the "
                                                   + "dilation, as in PyTorch; got " + outputPadding[axis]);
            }
        }
        int inChannels = x.size(1);
        int inPerGroup = inChannels / groups;
        int outPerGroup = weight.size(1);
        int outChannels = outPerGroup * groups;
        checkBias(bias, outChannels);
        int batch = x.size(0);
        int height = x.size(2);
        int width = x.size(3);
        int outHeight = (height - 1) * s.stride()[0] - 2 * s.padding()[0] + s.reach(0) + outputPadding[0];
        int outWidth = (width - 1) * s.stride()[1] - 2 * s.padding()[1] + s.reach(1) + outputPadding[1];
        if (outHeight < 1 || outWidth < 1) {
            throw new IllegalArgumentException("the padding leaves no output for the shape " + x.shape());
        }
        int places = height * width;
        int outPlaces = outHeight * outWidth;
        int groupRow = outPerGroup * s.kernel()[0] * s.kernel()[1];
        int rowLength = groupRow * groups;
        Windows windows = new Windows(outChannels, outHeight, outWidth, s, height, width);
        float[] in = x.data();
        float[] w = weight.data();
        float[] out = new float[batch * outChannels * outPlaces];
        images(batch, image -> {
            float[] columns = new float[rowLength * places];
            for (int gr = 0; gr < groups; gr++) {
                Matrix.part(w, gr * inPerGroup * groupRow, inPerGroup, groupRow).transpose()
                    .timesInto(Matrix.part(in, (image * inChannels + gr * inPerGroup) * places, inPerGroup, places),
                               columns, gr * groupRow * places, true);
            }
            windows.addBack(columns, out, image);
            addBias(out, bias, image, outChannels, outPlaces);
        });
        boolean forX = x.requiresGrad();
        boolean forWeight = weight.requiresGrad();
        Tensor[] parents = bias == null ? new Tensor[] {x, weight} : new Tensor[] {x, weight, bias};
        return Tensor.result(out, Shape.of(batch, outChannels, outHeight, outWidth), parents, g -> {
            float[] gx = forX ? new float[in.length] : null;
            float[][] perImage = new float[batch][];
            images(batch, image -> {
                float[] gColumns = new float[rowLength * places];
                windows.copy(g, image, gColumns, 0);
                if (forWeight) {
                    perImage[image] = new float[w.length];
                }
                for (int gr = 0; gr < groups; gr++) {
                    Matrix gTable = Matrix.part(gColumns, gr * groupRow * places, groupRow, places);
                    int xAt = (image * inChannels + gr * inPerGroup) * places;
                    if (forX) {
                        Matrix.part(w, gr * inPerGroup * groupRow, inPerGroup, groupRow)
                            .timesInto(gTable, gx, xAt, true);
                    }
                    if (forWeight) {
                        Matrix.part(in, xAt, inPerGroup, places)
                            .timesInto(gTable.transpose(), perImage[image], gr * inPerGroup * groupRow, true);
                    }
                }
            });
            return grads(gx, forWeight ? sum(perImage, w.length) : null, bias, g, batch, outChannels, outPlaces);
        });
    }

    private static void checkBias(Tensor bias, int outChannels) {
        if (bias != null && (bias.dim() != 1 || bias.size(0) != outChannels)) {
            throw new IllegalArgumentException("the bias needs one number per output channel (" + outChannels
                                               + "); got " + bias.shape());
        }
    }

    private static void addBias(float[] out, Tensor bias, int image, int outChannels, int places) {
        if (bias == null) {
            return;
        }
        float[] b = bias.data();
        for (int o = 0; o < outChannels; o++) {
            int at = (image * outChannels + o) * places;
            for (int p = at; p < at + places; p++) {
                out[p] += b[o];
            }
        }
    }

    /** The images' parts added up in order, so the sum is the same with any number of threads. */
    private static float[] sum(float[][] perImage, int length) {
        float[] total = new float[length];
        for (float[] part : perImage) {
            for (int i = 0; i < length; i++) {
                total[i] += part[i];
            }
        }
        return total;
    }

    private static float[][] grads(float[] gx, float[] gWeight, Tensor bias, float[] g, int batch, int outChannels,
                                   int places) {
        if (bias == null) {
            return new float[][] {gx, gWeight};
        }
        float[] gBias = new float[outChannels];
        for (int o = 0; o < outChannels; o++) {
            double total = 0;
            for (int image = 0; image < batch; image++) {
                total += Rows.sum(g, (image * outChannels + o) * places, places);
            }
            gBias[o] = (float) total;
        }
        return new float[][] {gx, gWeight, gBias};
    }

    /** Something to do for one image of a batch. */
    interface PerImage {
        void run(int image);
    }

    /**
     * Runs the work for every image: the images side by side on the threads when there are at least as many images
     * as threads (each image's matrix product then runs on its own thread), otherwise one image after the other
     * (each product on all threads).
     */
    static void images(int batch, PerImage work) {
        if (batch < Threads.count()) {
            for (int image = 0; image < batch; image++) {
                work.run(image);
            }
            return;
        }
        Threads.parallelFor(batch, 1, (start, end) -> {
            for (int image = start; image < end; image++) {
                work.run(image);
            }
        });
    }

    static void image(Tensor x, String who) {
        if (x.dim() != 4) {
            throw new IllegalArgumentException(who + " needs the shape (batch, channels, height, width); got "
                                               + x.shape() + " (for one image, add a batch axis: unsqueeze(0))");
        }
        if (x.size(1) == 0 || x.size(2) == 0 || x.size(3) == 0) {
            throw new IllegalArgumentException(who + " needs at least one channel and one pixel; got "
                                               + x.shape());
        }
    }

    /**
     * Where the window of a convolution reads: for every weight of a filter (channel c, row i, column j of the
     * window) and every place the window stops at, one number of the image, or 0 outside it (the padding).
     */
    private record Windows(int channels, int height, int width, Settings s, int outHeight, int outWidth) {
        /**
         * The table for one image, written from {@code to}: one row per weight (channel after channel, row after
         * row of the window), one column per place. With stride 1 the numbers one weight reads along a row of
         * places lie next to each other in the image, so they are copied as one run.
         */
        void copy(float[] in, int image, float[] columns, int to) {
            walk(image, (row, from, first, end) -> {
                int at = to + row;
                int sw = s.stride()[1];
                if (sw == 1) {
                    System.arraycopy(in, from + first, columns, at + first, end - first);
                } else {
                    for (int ox = first; ox < end; ox++) {
                        columns[at + ox] = in[from + ox * sw];
                    }
                }
            });
        }

        /** The way back: every pixel of image {@code image} collects the numbers of all the windows it was in. */
        void addBack(float[] gColumns, float[] back, int image) {
            int sw = s.stride()[1];
            walk(image, (row, to, first, end) -> {
                for (int ox = first; ox < end; ox++) {
                    back[to + ox * sw] += gColumns[row + ox];
                }
            });
        }

        /** One run of places along one row: where it starts in the table and in the image, and which places. */
        private interface Run {
            void at(int row, int image, int first, int end);
        }

        private void walk(int image, Run run) {
            int places = outHeight * outWidth;
            int kh = s.kernel()[0];
            int kw = s.kernel()[1];
            for (int c = 0; c < channels; c++) {
                for (int i = 0; i < kh; i++) {
                    for (int j = 0; j < kw; j++) {
                        int row = ((c * kh + i) * kw + j) * places;
                        int shift = j * s.dilation()[1] - s.padding()[1];  // the column read by place 0
                        int first = firstInside(shift);
                        int end = endInside(shift);
                        for (int oy = 0; oy < outHeight && first < end; oy++) {
                            int y = oy * s.stride()[0] - s.padding()[0] + i * s.dilation()[0];
                            if (y >= 0 && y < height) {
                                run.at(row + oy * outWidth, ((image * channels + c) * height + y) * width + shift,
                                       first, end);
                            }
                        }
                    }
                }
            }
        }

        /** The first place along a row whose column (place * stride + shift) lies inside the image. */
        private int firstInside(int shift) {
            int sw = s.stride()[1];
            return shift < 0 ? (-shift + sw - 1) / sw : 0;
        }

        /** One past the last place along a row whose column lies inside the image. */
        private int endInside(int shift) {
            int last = width - 1 - shift;
            return last < 0 ? 0 : Math.min(outWidth, last / s.stride()[1] + 1);
        }
    }
}
