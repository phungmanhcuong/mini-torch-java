package minitorch.nn;

import java.util.Arrays;

import minitorch.Rows;
import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Threads;
import minitorch.Torch;

/**
 * The calculations of the layers, as plain functions of tensors (PyTorch: {@code torch.nn.functional}, often
 * imported as {@code F}). A layer class holds the weights; the function here does the work.
 */
public final class Functional {
    private Functional() {
    }

    public static Tensor relu(Tensor x) {
        return x.relu();
    }

    public static Tensor tanh(Tensor x) {
        return x.tanh();
    }

    public static Tensor sigmoid(Tensor x) {
        return x.sigmoid();
    }

    public static Tensor silu(Tensor x) {
        return x.silu();
    }

    public static Tensor softmax(Tensor x, int dim) {
        return x.softmax(dim);
    }

    public static Tensor logSoftmax(Tensor x, int dim) {
        return x.logSoftmax(dim);
    }

    /** x . W^T + b, with W of shape (out, in); b may be null. */
    public static Tensor linear(Tensor x, Tensor weight, Tensor bias) {
        if (x.dim() == 0 || weight.dim() != 2 || x.size(-1) != weight.size(1)) {
            throw new IllegalArgumentException("a Linear layer with a weight of shape " + weight.shape()
                                               + " got the shape " + x.shape());
        }
        if (weight.dim() != 2 || (bias != null && (bias.dim() != 1 || bias.size(0) != weight.size(0)))) {
            throw new IllegalArgumentException("a Linear layer needs a weight of shape (out, in) and a bias of shape "
                                               + "(out); got " + weight.shape()
                                               + (bias == null ? "" : " and " + bias.shape()));
        }
        Tensor out = x.matmulTransposed(weight);
        return bias == null ? out : out.add(bias);
    }

    /** x . W^T, without a bias. */
    public static Tensor linear(Tensor x, Tensor weight) {
        return linear(x, weight, null);
    }

    /**
     * The rows of {@code table} for ids given as a tensor of whole numbers (PyTorch: {@code F.embedding(ids, table)}).
     * No gradient flows to the ids.
     */
    public static Tensor embedding(Tensor ids, Tensor table) {
        float[] values = ids.data();
        int[] whole = new int[values.length];
        for (int i = 0; i < whole.length; i++) {
            whole[i] = (int) values[i];
            if (whole[i] != values[i]) {
                throw new IllegalArgumentException("an id must be a whole number, got " + values[i]);
            }
        }
        return embedding(whole, ids.shape().sizes(), table);
    }

    /** The rows of {@code table} for these ids; the result has the shape of the ids plus the row length. */
    public static Tensor embedding(int[] ids, int[] idsShape, Tensor table) {
        if (Shape.of(idsShape).count() != ids.length) {
            throw new IllegalArgumentException("the shape " + Shape.of(idsShape) + " does not hold " + ids.length
                                               + " ids");
        }
        if (table.dim() != 2) {
            throw new IllegalArgumentException("an embedding table has two axes (ids, numbers per id); got "
                                               + table.shape());
        }
        int[] shape = Arrays.copyOf(idsShape, idsShape.length + 1);
        shape[idsShape.length] = table.size(1);
        return table.indexSelect(0, ids).reshape(shape);
    }

    /** The mean of the squared differences. */
    public static Tensor mseLoss(Tensor input, Tensor target) {
        if (!input.shape().equals(target.shape())) {
            throw new IllegalArgumentException("mseLoss needs two tensors of one shape, got " + input.shape() + " and "
                                               + target.shape());
        }
        Tensor difference = input.sub(target);
        return difference.mul(difference).mean();
    }

    /** {@link #crossEntropy(Tensor, int[], int)} that leaves out rows whose target is -100, as PyTorch does. */
    public static Tensor crossEntropy(Tensor scores, int[] targets) {
        return crossEntropy(scores, targets, -100);
    }

    /**
     * The mean over the rows of -log(probability of the right class), from raw scores of shape (rows, classes).
     * Worked out as log(sum of e^score) - score of the right class, with the biggest score taken off every score
     * first, so that nothing overflows and small differences between huge scores are kept. The gradient of a row is (probabilities - 1 at the right class) / rows counted. Rows whose
     * target is {@code ignoreIndex} are not counted; with no row counted the loss is NaN, as in PyTorch.
     */
    public static Tensor crossEntropy(Tensor scores, int[] targets, int ignoreIndex) {
        if (scores.dim() != 2 || scores.size(0) != targets.length) {
            throw new IllegalArgumentException("crossEntropy needs scores of shape (rows, classes) and one target per "
                                               + "row; got " + scores.shape() + " and " + targets.length
                                               + " targets (reshape a longer shape to two axes first)");
        }
        int rows = scores.size(0);
        int classes = scores.size(1);
        int[] right = targets.clone();
        float[] x = scores.data();
        int counted = 0;
        for (int r = 0; r < rows; r++) {
            if (right[r] == ignoreIndex) {
                continue;
            }
            if (right[r] < 0 || right[r] >= classes) {
                throw new IndexOutOfBoundsException("target " + right[r] + " in row " + r + ", but there are "
                                                    + classes + " classes");
            }
            counted++;
        }
        float[] tops = new float[rows];
        double[] logSums = new double[rows];  // kept apart from the top score: added to a huge score it would vanish
        double[] losses = new double[rows];
        Threads.parallelFor(rows, Math.max(1, Threads.PIECE / Math.max(1, classes)), (start, end) -> {
            for (int r = start; r < end; r++) {  // every row on its own, so the threads never share a number
                if (right[r] == ignoreIndex) {
                    continue;
                }
                float top = Rows.max(x, r * classes, classes);
                tops[r] = top;
                logSums[r] = Rows.logSumExp(x, r * classes, classes, top);
                losses[r] = logSums[r] - ((double) x[r * classes + right[r]] - top);
            }
        });
        double total = 0;
        for (double rowLoss : losses) {  // added up in order, so the loss does not depend on the number of threads
            total += rowLoss;
        }
        final int count = counted;
        float loss = count == 0 ? Float.NaN : (float) (total / count);
        return Tensor.result(new float[] {loss}, Shape.of(), new Tensor[] {scores}, g -> {
            float[] back = new float[x.length];
            Threads.parallelFor(rows, Math.max(1, Threads.PIECE / Math.max(1, classes)), (start, end) -> {
                for (int r = start; r < end; r++) {
                    if (right[r] == ignoreIndex) {
                        continue;
                    }
                    double each = (double) g[0] / count;
                    // probability * each for every class: e^(score - top) * e^(-logSum) * each
                    Rows.expScaled(x, r * classes, classes, tops[r], (float) (Math.exp(-logSums[r]) * each), back,
                                   r * classes);
                    // The right class has probability - 1, worked out directly: near a sure answer it is tiny.
                    int at = r * classes + right[r];
                    back[at] = (float) (each * Math.expm1((double) x[at] - tops[r] - logSums[r]));
                }
            });
            return new float[][] {back};
        });
    }

    /**
     * Along the last axis: take off the mean, divide by the spread, then scale by weight and shift by bias
     * (PyTorch: {@code F.layer_norm}), in one pass over each row. With xn the divided numbers and gw the gradient
     * times weight, the gradient of x is (gw - mean(gw) - xn * mean(gw * xn)) / spread; the weight collects
     * gradient * xn and the bias the gradient, added up over the rows.
     */
    public static Tensor layerNorm(Tensor x, Tensor weight, Tensor bias, double eps) {
        return normalize(x, weight, bias, eps, true);
    }

    /**
     * Along the last axis: divide by the root mean square, then scale by weight (PyTorch: {@code F.rms_norm}), in
     * one pass over each row. With xn the divided numbers and gw the gradient times weight, the gradient of x is
     * (gw - xn * mean(gw * xn)) / root mean square; the weight collects gradient * xn, added up over the rows.
     */
    public static Tensor rmsNorm(Tensor x, Tensor weight, double eps) {
        return normalize(x, weight, null, eps, false);
    }

    /** The two norms share everything but one step: LayerNorm takes the mean off first (centered), RMSNorm does not. */
    private static Tensor normalize(Tensor x, Tensor weight, Tensor bias, double eps, boolean centered) {
        int size = weight.numel();
        if (x.dim() == 0 || x.size(-1) != size || weight.dim() != 1 || (bias != null && !bias.shape().equals(weight.shape()))) {
            throw new IllegalArgumentException("a norm over " + size + " numbers got the shape " + x.shape());
        }
        int rows = size == 0 ? 0 : x.numel() / size;
        float[] in = x.data();
        float[] w = weight.data();
        float[] b = bias == null ? null : bias.data();
        float[] normed = new float[in.length];
        float[] inverse = new float[rows];
        float[] out = new float[in.length];
        float small = (float) eps;
        int perThread = Math.max(1, Threads.PIECE / Math.max(1, size));
        Threads.parallelFor(rows, perThread, (start, end) -> {
            for (int r = start; r < end; r++) {
                int at = r * size;
                float mean = centered ? (float) (Rows.sum(in, at, size) / size) : 0f;
                float inv = (float) (1.0 / Math.sqrt((float) (Rows.sumSquares(in, at, size, mean) / size) + small));
                inverse[r] = inv;
                for (int c = 0; c < size; c++) {
                    normed[at + c] = (in[at + c] - mean) * inv;
                }
                if (b == null) {
                    for (int c = 0; c < size; c++) {
                        out[at + c] = normed[at + c] * w[c];
                    }
                } else {
                    for (int c = 0; c < size; c++) {
                        out[at + c] = normed[at + c] * w[c] + b[c];
                    }
                }
            }
        });
        Tensor[] parents = bias == null ? new Tensor[] {x, weight} : new Tensor[] {x, weight, bias};
        return Tensor.result(out, x.shape(), parents, g -> {
            float[] gx = new float[in.length];
            Threads.parallelFor(rows, perThread, (start, end) -> {
                for (int r = start; r < end; r++) {
                    int at = r * size;
                    float meanGw = centered ? (float) (Rows.dot(g, at, w, 0, size) / size) : 0f;
                    float meanGwNormed = (float) (Rows.dot(g, at, w, 0, normed, at, size) / size);
                    float inv = inverse[r];
                    for (int c = 0; c < size; c++) {
                        gx[at + c] = inv * (g[at + c] * w[c] - meanGw - normed[at + c] * meanGwNormed);
                    }
                }
            });
            // The weight's and the bias's gradients are sums down the columns. The rows are cut into groups of a fixed
            // size (it depends on the shape only, not on the threads); each group adds up its rows in order, row by
            // row, and the groups are then added in order: the same result with any number of threads.
            int perGroup = Math.max(1, Threads.PIECE / Math.max(1, size));
            int groups = (rows + perGroup - 1) / perGroup;
            float[][] forWeight = new float[groups][];
            float[][] forBias = new float[groups][];
            Threads.parallelFor(groups, 1, (start, end) -> {
                for (int group = start; group < end; group++) {
                    float[] sumWeight = new float[size];
                    float[] sumBias = new float[size];
                    for (int r = group * perGroup; r < Math.min(rows, (group + 1) * perGroup); r++) {
                        int at = r * size;
                        for (int c = 0; c < size; c++) {
                            sumWeight[c] += g[at + c] * normed[at + c];
                            sumBias[c] += g[at + c];
                        }
                    }
                    forWeight[group] = sumWeight;
                    forBias[group] = sumBias;
                }
            });
            float[] gWeight = new float[size];
            float[] gBias = new float[size];
            for (int group = 0; group < groups; group++) {
                for (int c = 0; c < size; c++) {
                    gWeight[c] += forWeight[group][c];
                    gBias[c] += forBias[group][c];
                }
            }
            return bias == null ? new float[][] {gx, gWeight} : new float[][] {gx, gWeight, gBias};
        });
    }

    /** In training: each number becomes 0 with chance p, the others are scaled by 1 / (1 - p). Otherwise: x itself. */
    public static Tensor dropout(Tensor x, double p, boolean training) {
        if (!(p >= 0.0 && p <= 1.0)) {
            throw new IllegalArgumentException("the dropout chance must be between 0 and 1, got " + p);
        }
        if (!training || p == 0.0) {
            return x;
        }
        Tensor mask = Torch.rand(x.shape().sizes());
        float[] keep = mask.data();
        float scale = p >= 1.0 ? 0f : (float) (1.0 / (1.0 - p));
        for (int i = 0; i < keep.length; i++) {
            keep[i] = keep[i] >= p ? scale : 0f;
        }
        return x.mul(mask);
    }

    // ----- images: tensors of shape (batch, channels, height, width)

    /**
     * A 2-D convolution (PyTorch: {@code F.conv2d}). A small window (the kernel) slides over each image; at every
     * place, the output is the weighted sum of the numbers under the window, one sum for each output channel. The
     * weight has shape (out channels, in channels, kernel height, kernel width); bias may be null. {@code padding}
     * adds that many rows and columns of zeros on every side; {@code stride} is how far the window moves each time.
     *
     * <p>How: the numbers under each window are laid out as one row ({@link #patches}); then all the sums are one
     * matrix product, rows times the weights. The gradients follow from those two steps.
     */
    public static Tensor conv2d(Tensor x, Tensor weight, Tensor bias, int stride, int padding) {
        return convolve(x, weight, bias, stride, padding);
    }

    /** A convolution with stride 1 and no padding; bias may be null. */
    public static Tensor conv2d(Tensor x, Tensor weight, Tensor bias) {
        return convolve(x, weight, bias, 1, 0);
    }

    /** A convolution with stride 1, no padding and no bias. */
    public static Tensor conv2d(Tensor x, Tensor weight) {
        return convolve(x, weight, null, 1, 0);
    }

    private static Tensor convolve(Tensor x, Tensor weight, Tensor bias, int stride, int padding) {
        image(x, "conv2d");
        if (weight.dim() != 4 || x.size(1) != weight.size(1)) {
            throw new IllegalArgumentException("a convolution for " + (weight.dim() == 4 ? weight.size(1) : "?")
                                               + " channels got the shape " + x.shape());
        }
        int outChannels = weight.size(0);
        if (x.size(2) == 0 || x.size(3) == 0) {
            throw new IllegalArgumentException("conv2d needs an image with at least one pixel; got " + x.shape());
        }
        if (outChannels == 0 || x.size(1) == 0 || (bias != null && (bias.dim() != 1 || bias.size(0) != outChannels))) {
            throw new IllegalArgumentException("a convolution needs at least one channel in and out, and a bias with "
                                               + "one number per output channel; got the weight " + weight.shape()
                                               + (bias == null ? "" : " and the bias " + bias.shape()));
        }
        int outHeight = outSize(x.size(2), weight.size(2), stride, padding);
        int outWidth = outSize(x.size(3), weight.size(3), stride, padding);
        Tensor rows = patches(x, weight.size(2), weight.size(3), stride, padding);  // (batch, places, in * kh * kw)
        Tensor sums = rows.matmulTransposed(weight.reshape(outChannels, -1));        // (batch, places, out)
        Tensor out = sums.transpose(1, 2).reshape(x.size(0), outChannels, outHeight, outWidth);
        return bias == null ? out : out.add(bias.reshape(1, outChannels, 1, 1));
    }

    /**
     * For every place the window stops at, the numbers under it as one row: channel after channel, row after row.
     * The result has shape (batch, places, channels * kernel height * kernel width). Outside the image the numbers
     * are 0 (the padding). Going back, each number of the image collects the gradients of all the windows it was in.
     */
    static Tensor patches(Tensor x, int kernelHeight, int kernelWidth, int stride, int padding) {
        int batch = x.size(0);
        int channels = x.size(1);
        int height = x.size(2);
        int width = x.size(3);
        int outHeight = outSize(height, kernelHeight, stride, padding);
        int outWidth = outSize(width, kernelWidth, stride, padding);
        int places = outHeight * outWidth;
        int rowLength = channels * kernelHeight * kernelWidth;
        float[] in = x.data();
        float[] rows = new float[batch * places * rowLength];
        Threads.parallelFor(batch * places, Math.max(1, Threads.PIECE / rowLength), (start, end) -> {
            for (int r = start; r < end; r++) {
                int image = r / places;
                int top = (r % places) / outWidth * stride - padding;
                int left = (r % places) % outWidth * stride - padding;
                int to = r * rowLength;
                int first = Math.max(0, -left);  // the part of the window's width that lies inside the image
                int last = Math.min(kernelWidth, width - left);
                for (int c = 0; c < channels; c++) {
                    for (int i = 0; i < kernelHeight; i++, to += kernelWidth) {
                        int y = top + i;
                        if (y < 0 || y >= height) {
                            continue;
                        }
                        int from = ((image * channels + c) * height + y) * width + left;
                        for (int j = first; j < last; j++) {
                            rows[to + j] = in[from + j];
                        }
                    }
                }
            }
        });
        return Tensor.result(rows, Shape.of(batch, places, rowLength), new Tensor[] {x}, g -> {
            float[] back = new float[in.length];
            Threads.parallelFor(batch, 1, (start, end) -> {  // one image per piece: no two threads write one number
                for (int r = start * places; r < end * places; r++) {
                    int image = r / places;
                    int top = (r % places) / outWidth * stride - padding;
                    int left = (r % places) % outWidth * stride - padding;
                    int from = r * rowLength;
                    int first = Math.max(0, -left);
                    int last = Math.min(kernelWidth, width - left);
                    for (int c = 0; c < channels; c++) {
                        for (int i = 0; i < kernelHeight; i++, from += kernelWidth) {
                            int y = top + i;
                            if (y < 0 || y >= height) {
                                continue;
                            }
                            int to = ((image * channels + c) * height + y) * width + left;
                            for (int j = first; j < last; j++) {
                                back[to + j] += g[from + j];
                            }
                        }
                    }
                }
            });
            return new float[][] {back};
        });
    }

    /** Max pooling with squares side by side: the stride is the kernel size, and there is no padding. */
    public static Tensor maxPool2d(Tensor x, int kernelSize) {
        return maxPool2d(x, kernelSize, kernelSize, 0);
    }

    /**
     * The biggest number under each window (PyTorch: {@code F.max_pool2d}): a smaller image that keeps the strongest
     * signal of each neighbourhood. The padding counts as "smaller than everything". Going back, the gradient of
     * each output goes to the one number that was the biggest (the first one on a tie). A NaN under a window counts
     * as the biggest, as in PyTorch.
     */
    public static Tensor maxPool2d(Tensor x, int kernelSize, int stride, int padding) {
        image(x, "maxPool2d");
        if (x.size(1) == 0 || x.size(2) == 0 || x.size(3) == 0) {
            throw new IllegalArgumentException("maxPool2d needs at least one channel and one pixel; got " + x.shape());
        }
        if (padding * 2 > kernelSize) {
            throw new IllegalArgumentException("the padding can be at most half the kernel size, as in PyTorch");
        }
        int planes = x.size(0) * x.size(1);
        int height = x.size(2);
        int width = x.size(3);
        int outHeight = outSize(height, kernelSize, stride, padding);
        int outWidth = outSize(width, kernelSize, stride, padding);
        float[] in = x.data();
        float[] best = new float[planes * outHeight * outWidth];
        int[] places = new int[best.length];
        Threads.parallelFor(planes, Math.max(1, Threads.PIECE / Math.max(1, height * width)), (start, end) -> {
            for (int p = start; p < end; p++) {
                for (int oy = 0; oy < outHeight; oy++) {
                    for (int ox = 0; ox < outWidth; ox++) {
                        int at = -1;
                        for (int i = 0; i < kernelSize; i++) {
                            int y = oy * stride - padding + i;
                            if (y < 0 || y >= height) {
                                continue;
                            }
                            for (int j = 0; j < kernelSize; j++) {
                                int col = ox * stride - padding + j;
                                if (col < 0 || col >= width) {
                                    continue;
                                }
                                int here = (p * height + y) * width + col;
                                if (at < 0 || in[here] > in[at] || (Float.isNaN(in[here]) && !Float.isNaN(in[at]))) {
                                    at = here;
                                }
                            }
                        }
                        int to = (p * outHeight + oy) * outWidth + ox;
                        places[to] = at;
                        best[to] = in[at];
                    }
                }
            }
        });
        return Tensor.result(best, Shape.of(x.size(0), x.size(1), outHeight, outWidth), new Tensor[] {x}, g -> {
            float[] back = new float[in.length];
            for (int i = 0; i < g.length; i++) {
                back[places[i]] += g[i];
            }
            return new float[][] {back};
        });
    }

    /** How many places a window of this size has along one side: floor((size + 2 * padding - kernel) / stride) + 1. */
    static int outSize(int size, int kernel, int stride, int padding) {
        if (kernel < 1 || stride < 1 || padding < 0) {
            throw new IllegalArgumentException("the kernel and the stride must be at least 1, the padding at least 0");
        }
        int room = size + 2 * padding - kernel;
        if (room < 0) {
            throw new IllegalArgumentException("a window of " + kernel + " does not fit in " + size + " with padding "
                                               + padding);
        }
        return room / stride + 1;
    }

    private static void image(Tensor x, String who) {
        if (x.dim() != 4) {
            throw new IllegalArgumentException(who + " needs the shape (batch, channels, height, width); got "
                                               + x.shape() + " (for one image, add a batch axis: unsqueeze(0))");
        }
    }
}
