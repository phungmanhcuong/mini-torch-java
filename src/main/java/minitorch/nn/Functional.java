package minitorch.nn;

import java.util.Arrays;

import minitorch.Matrix;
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

    /**
     * GELU: x times the share of the standard bell curve below x (PyTorch: {@code F.gelu(x)}). Like relu, but
     * smooth: a small negative number gives a small negative result, not 0.
     */
    public static Tensor gelu(Tensor x) {
        return Elementwise.gelu(x);
    }

    /**
     * GELU in one of PyTorch's two forms: "none" is the exact one, "tanh" the older shortcut
     * 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) that GPT-2 and others were trained with
     * (PyTorch: {@code F.gelu(x, approximate=...)}).
     */
    public static Tensor gelu(Tensor x, String approximate) {
        switch (approximate) {
            case "none":
                return Elementwise.gelu(x);
            case "tanh":
                return Elementwise.geluTanh(x);
            default:
                throw new IllegalArgumentException("gelu knows the forms \"none\" and \"tanh\"; got \""
                                                   + approximate + "\"");
        }
    }

    /** x for a positive number, 0.01 * x otherwise (PyTorch: {@code F.leaky_relu(x)}). */
    public static Tensor leakyRelu(Tensor x) {
        return Elementwise.leakyRelu(x, 0.01);
    }

    /**
     * x for a positive number, negativeSlope * x otherwise, so a negative number still passes a little gradient
     * (PyTorch: {@code F.leaky_relu(x, negative_slope)}).
     */
    public static Tensor leakyRelu(Tensor x, double negativeSlope) {
        return Elementwise.leakyRelu(x, negativeSlope);
    }

    /** {@link #elu(Tensor, double)} with alpha = 1. */
    public static Tensor elu(Tensor x) {
        return Elementwise.elu(x, 1.0);
    }

    /** x for a positive number, alpha * (e^x - 1) otherwise: smooth, and never below -alpha (PyTorch: {@code F.elu}). */
    public static Tensor elu(Tensor x, double alpha) {
        return Elementwise.elu(x, alpha);
    }

    /** {@link #softplus(Tensor, double, double)} with beta = 1 and threshold = 20, PyTorch's defaults. */
    public static Tensor softplus(Tensor x) {
        return Elementwise.softplus(x, 1.0, 20.0);
    }

    /**
     * log(1 + e^(beta * x)) / beta: a smooth relu that is always above 0 (PyTorch: {@code F.softplus}). Where
     * beta * x is above {@code threshold} the result is x itself, as in PyTorch.
     */
    public static Tensor softplus(Tensor x, double beta, double threshold) {
        return Elementwise.softplus(x, beta, threshold);
    }

    /** x * tanh(log(1 + e^x)) (PyTorch: {@code F.mish}). */
    public static Tensor mish(Tensor x) {
        return Elementwise.mish(x);
    }

    /**
     * A cheap stand-in for silu, made of straight lines and one parabola: 0 below -3, x above 3, x * (x + 3) / 6
     * between (PyTorch: {@code F.hardswish}).
     */
    public static Tensor hardswish(Tensor x) {
        return Elementwise.hardswish(x);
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
        // One operation, not a product followed by an addition: the weight table is read "turned" (no transposed
        // copy), and the bias is added to the product's rows in place.
        int in = weight.size(1);
        int out = weight.size(0);
        int rows = x.shape().without(-1).count();
        Matrix a = new Matrix(x.data(), rows, in);
        Matrix w = new Matrix(weight.data(), out, in);
        float[] y = a.times(w.transpose());
        if (bias != null) {
            float[] b = bias.data();
            Threads.parallelFor(rows, Math.max(1, Threads.PIECE / Math.max(1, out)), (start, end) -> {
                for (int at = start * out; at < end * out; at += out) {
                    for (int c = 0; c < out; c++) {
                        y[at + c] += b[c];
                    }
                }
            });
        }
        boolean forX = x.requiresGrad();
        boolean forWeight = weight.requiresGrad();
        boolean forBias = bias != null && bias.requiresGrad();
        Tensor[] parents = bias == null ? new Tensor[] {x, weight} : new Tensor[] {x, weight, bias};
        return Tensor.result(y, x.shape().with(-1, out), parents, g -> {
            Matrix gm = new Matrix(g, rows, out);
            float[] gx = forX ? gm.times(w) : null;  // (rows, out) . (out, in)
            float[] gWeight = forWeight ? gm.transpose().times(a) : null;  // (out, rows) . (rows, in)
            return bias == null ? new float[][] {gx, gWeight}
                                : new float[][] {gx, gWeight, forBias ? columnSums(g, rows, out) : null};
        });
    }

    /**
     * The sum of every column of a (rows, size) table. The rows are cut into groups of a fixed size (it depends on
     * the shape only, not on the threads); each group adds up its rows in order, and the groups are then added in
     * order: the same result with any number of threads.
     */
    private static float[] columnSums(float[] table, int rows, int size) {
        int perGroup = Math.max(1, Threads.PIECE / Math.max(1, size));
        int groups = (rows + perGroup - 1) / perGroup;
        float[][] partial = new float[groups][];
        Threads.parallelFor(groups, 1, (start, end) -> {
            for (int group = start; group < end; group++) {
                float[] sums = new float[size];
                for (int r = group * perGroup; r < Math.min(rows, (group + 1) * perGroup); r++) {
                    Rows.addTo(table, r * size, size, sums);
                }
                partial[group] = sums;
            }
        });
        float[] sums = new float[size];
        for (float[] part : partial) {
            for (int c = 0; c < size; c++) {
                sums[c] += part[c];
            }
        }
        return sums;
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

    /**
     * The rows of {@code table} for these ids, where the row {@code paddingIdx} stands for "nothing here": it is
     * read like any other row, but no gradient flows to it, so training never changes it (PyTorch:
     * {@code F.embedding(ids, table, padding_idx)}).
     */
    public static Tensor embedding(int[] ids, int[] idsShape, Tensor table, int paddingIdx) {
        return Shaping.embedding(ids, idsShape, table, paddingIdx);
    }

    /**
     * Adds numbers around a tensor (PyTorch: {@code F.pad(x, pad, mode, value)}). {@code pad} holds pairs
     * (before, after), the first pair for the last axis, the next for the axis before it, and so on. The modes:
     * "constant" fills with {@code value} (and a negative count cuts numbers away), "reflect" mirrors the tensor at
     * its edge without repeating the edge, "replicate" repeats the edge, "circular" wraps around.
     */
    public static Tensor pad(Tensor x, int[] pad, String mode, double value) {
        return Shaping.pad(x, pad, mode, value);
    }

    /** Padding with zeros. */
    public static Tensor pad(Tensor x, int... pad) {
        return Shaping.pad(x, pad, "constant", 0.0);
    }

    /**
     * For each id a row of zeros with a 1 at the id's place (PyTorch: {@code F.one_hot}). The result has the shape
     * of the ids plus one axis of {@code numClasses}; -1 takes the biggest id plus 1. PyTorch gives whole numbers;
     * here they are 32-bit floats like everything else.
     */
    public static Tensor oneHot(int[] ids, int[] idsShape, int numClasses) {
        return Shaping.oneHot(ids, idsShape, numClasses);
    }

    /** One row per id: the shape (ids, numClasses). */
    public static Tensor oneHot(int[] ids, int numClasses) {
        return Shaping.oneHot(ids, new int[] {ids.length}, numClasses);
    }

    /**
     * Scales the numbers along one axis so that their length is 1 (PyTorch: {@code F.normalize(x, p, dim, eps)}):
     * x / max(length, eps), where the length is (sum of |x|^p)^(1/p). A line of zeros stays zeros.
     */
    public static Tensor normalize(Tensor x, double p, int dim, double eps) {
        return Shaping.normalize(x, p, dim, eps);
    }

    /** normalize with the usual length (p = 2) along axis 1 and eps = 1e-12: PyTorch's defaults. */
    public static Tensor normalize(Tensor x) {
        return Shaping.normalize(x, 2.0, 1, 1e-12);
    }

    /**
     * For each output number k: x1 . A[k] . x2 + b[k], a weighted sum over every pair of one number of x1 and one
     * of x2 (PyTorch: {@code F.bilinear}). The weight has the shape (out, in1, in2); the bias may be null. The two
     * inputs have the same axes in front of their last one.
     */
    public static Tensor bilinear(Tensor first, Tensor second, Tensor weight, Tensor bias) {
        return Shaping.bilinear(first, second, weight, bias);
    }

    /**
     * Normalizes the channels in groups (PyTorch: {@code F.group_norm}): for each item of the batch, each group of
     * channels has its mean taken off and is divided by its spread, over the group's channels and every place;
     * then each channel is scaled by its weight and shifted by its bias (either may be null). The input has the
     * shape (batch, channels, ...). Unlike BatchNorm it does not look at the other items of the batch.
     */
    public static Tensor groupNorm(Tensor x, int numGroups, Tensor weight, Tensor bias, double eps) {
        return Shaping.groupNorm(x, numGroups, weight, bias, eps);
    }

    /** The mean of the squared differences. */
    public static Tensor mseLoss(Tensor input, Tensor target) {
        return Losses.mse(input, target, Reduction.MEAN);
    }

    /** The squared differences: all of them, their mean or their sum (PyTorch: {@code F.mse_loss(..., reduction)}). */
    public static Tensor mseLoss(Tensor input, Tensor target, Reduction reduction) {
        return Losses.mse(input, target, reduction);
    }

    /** The mean of the absolute differences (PyTorch: {@code F.l1_loss}). One far-off item pulls less than in mseLoss. */
    public static Tensor l1Loss(Tensor input, Tensor target) {
        return Losses.l1(input, target, Reduction.MEAN);
    }

    public static Tensor l1Loss(Tensor input, Tensor target, Reduction reduction) {
        return Losses.l1(input, target, reduction);
    }

    /** {@link #smoothL1Loss(Tensor, Tensor, double, Reduction)} with beta = 1 and the mean. */
    public static Tensor smoothL1Loss(Tensor input, Tensor target) {
        return Losses.smoothL1(input, target, 1.0, Reduction.MEAN);
    }

    /**
     * Squared for a small difference d, absolute for a big one: 0.5 * d^2 / beta where |d| is below beta,
     * |d| - 0.5 * beta otherwise (PyTorch: {@code F.smooth_l1_loss}). With beta = 0 it is l1Loss.
     */
    public static Tensor smoothL1Loss(Tensor input, Tensor target, double beta, Reduction reduction) {
        return Losses.smoothL1(input, target, beta, reduction);
    }

    /** {@link #huberLoss(Tensor, Tensor, double, Reduction)} with delta = 1 and the mean. */
    public static Tensor huberLoss(Tensor input, Tensor target) {
        return Losses.huber(input, target, 1.0, Reduction.MEAN);
    }

    /**
     * 0.5 * d^2 where the difference |d| is at most delta, delta * (|d| - 0.5 * delta) otherwise (PyTorch:
     * {@code F.huber_loss}): smoothL1Loss times delta.
     */
    public static Tensor huberLoss(Tensor input, Tensor target, double delta, Reduction reduction) {
        return Losses.huber(input, target, delta, reduction);
    }

    /**
     * The loss for log-probabilities and one right class per row (PyTorch: {@code F.nll_loss}): minus the input at
     * the right class, times that class's weight when {@code weight} (one number per class, or null) is given. Rows
     * whose target is {@code ignoreIndex} are left out. The mean divides by the sum of the counted rows' weights.
     * The input has the shape (rows, classes); it is usually the result of logSoftmax.
     */
    public static Tensor nllLoss(Tensor logProbabilities, int[] targets, Tensor weight, int ignoreIndex,
                                 Reduction reduction) {
        return Losses.nll(logProbabilities, targets, weight, ignoreIndex, reduction);
    }

    /** nllLoss with no class weights, leaving out the target -100, and the mean: PyTorch's defaults. */
    public static Tensor nllLoss(Tensor logProbabilities, int[] targets) {
        return Losses.nll(logProbabilities, targets, null, -100, Reduction.MEAN);
    }

    /**
     * The loss for a yes-or-no answer given as a probability (PyTorch: {@code F.binary_cross_entropy}):
     * -(target * log(p) + (1 - target) * log(1 - p)) per number, times {@code weight} when it is given (null for
     * none; it is broadcast). As in PyTorch a logarithm is never taken below -100, so p = 0 or 1 gives a big
     * loss, not an infinite one. No gradient flows to the target.
     */
    public static Tensor binaryCrossEntropy(Tensor input, Tensor target, Tensor weight, Reduction reduction) {
        return Losses.binaryCrossEntropy(input, target, weight, reduction);
    }

    public static Tensor binaryCrossEntropy(Tensor input, Tensor target) {
        return Losses.binaryCrossEntropy(input, target, null, Reduction.MEAN);
    }

    /**
     * The same loss from raw scores: the sigmoid is part of it, worked out in a way that cannot overflow (PyTorch:
     * {@code F.binary_cross_entropy_with_logits}). {@code posWeight} (null for none; usually one number per class)
     * multiplies the loss of the items whose target is 1: a way to make up for rare positives. No gradient flows
     * to the target.
     */
    public static Tensor binaryCrossEntropyWithLogits(Tensor input, Tensor target, Tensor weight, Tensor posWeight,
                                                      Reduction reduction) {
        return Losses.binaryCrossEntropyWithLogits(input, target, weight, posWeight, reduction);
    }

    public static Tensor binaryCrossEntropyWithLogits(Tensor input, Tensor target) {
        return Losses.binaryCrossEntropyWithLogits(input, target, null, null, Reduction.MEAN);
    }

    /**
     * How far a spread of probabilities is from a target spread (PyTorch: {@code F.kl_div}). The input holds
     * log-probabilities; the target holds probabilities, or their logarithms when {@code logTarget} is true. Per
     * number: target * (log(target) - input), and 0 where the target is 0. {@code Reduction.BATCH_MEAN}, the sum
     * divided by the number of rows, is the value the math books call the KL divergence. No gradient flows to
     * the target.
     */
    public static Tensor klDiv(Tensor input, Tensor target, Reduction reduction, boolean logTarget) {
        return Losses.klDiv(input, target, reduction, logTarget);
    }

    /** klDiv with the mean over every number and a target of probabilities: PyTorch's defaults. */
    public static Tensor klDiv(Tensor input, Tensor target) {
        return Losses.klDiv(input, target, Reduction.MEAN, false);
    }

    /**
     * Pulls two rows of numbers to point the same way (label 1) or apart (label -1) (PyTorch:
     * {@code F.cosine_embedding_loss}). With cos the cosine of the angle between the rows: 1 - cos for the label
     * 1, max(0, cos - margin) for the label -1. The inputs have the shape (rows, numbers), the labels (rows).
     */
    public static Tensor cosineEmbeddingLoss(Tensor first, Tensor second, Tensor labels, double margin,
                                             Reduction reduction) {
        return Losses.cosineEmbedding(first, second, labels, margin, reduction);
    }

    /**
     * Asks that the first number be above the second by at least the margin where the label is 1, and the other
     * way round where it is -1 (PyTorch: {@code F.margin_ranking_loss}): max(0, -label * (first - second) + margin).
     */
    public static Tensor marginRankingLoss(Tensor first, Tensor second, Tensor labels, double margin,
                                           Reduction reduction) {
        return Losses.marginRanking(first, second, labels, margin, reduction);
    }

    /**
     * Cross-entropy with every option of PyTorch's {@code F.cross_entropy}: {@code weight} holds one weight per
     * class (null for none), rows whose target is {@code ignoreIndex} are left out, and {@code labelSmoothing}
     * (0 to 1) moves that share of each target from the right class to an even spread over all classes, which
     * keeps a model from becoming too sure. The mean divides by the sum of the counted rows' class weights.
     */
    public static Tensor crossEntropy(Tensor scores, int[] targets, Tensor weight, int ignoreIndex,
                                      Reduction reduction, double labelSmoothing) {
        if (weight == null && reduction == Reduction.MEAN && labelSmoothing == 0.0) {
            return crossEntropy(scores, targets, ignoreIndex);  // the plain case has its own, faster calculation
        }
        return Losses.crossEntropy(scores, targets, weight, ignoreIndex, reduction, labelSmoothing);
    }

    /**
     * Cross-entropy against a probability for every class (rows that add up to 1), not one right class (PyTorch:
     * {@code F.cross_entropy} with a target of the scores' shape). The mean divides by the number of rows.
     */
    public static Tensor crossEntropy(Tensor scores, Tensor probabilities, Tensor weight, Reduction reduction,
                                      double labelSmoothing) {
        return Losses.crossEntropy(scores, probabilities, weight, reduction, labelSmoothing);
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
                Rows.shiftScale(in, at, size, mean, inv, normed, at);
                Rows.scaleByWeights(normed, at, size, w, b, out, at);
            }
        });
        Tensor[] parents = bias == null ? new Tensor[] {x, weight} : new Tensor[] {x, weight, bias};
        return Tensor.result(out, x.shape(), parents, g -> {
            // The weight's and the bias's gradients are sums down the columns. The rows are cut into groups of a fixed
            // size (it depends on the shape only, not on the threads); each group adds up its rows in order, and
            // the groups are then added in order: the same result with any number of threads. A row's own gradient
            // is worked out in the same visit, while the row is still in the processor's nearest cache.
            float[] gx = new float[in.length];
            int perGroup = Math.max(1, Threads.PIECE / Math.max(1, size));
            int groups = (rows + perGroup - 1) / perGroup;
            float[][] forWeight = new float[groups][];
            float[][] forBias = new float[groups][];
            Threads.parallelFor(groups, 1, (start, end) -> {
                for (int group = start; group < end; group++) {
                    float[] sumWeight = new float[size];
                    float[] sumBias = b == null ? null : new float[size];
                    double[] dots = new double[2];  // the sums of g * w and of g * w * normed over one row
                    for (int r = group * perGroup; r < Math.min(rows, (group + 1) * perGroup); r++) {
                        int at = r * size;
                        Rows.normSums(g, at, size, w, normed, sumBias, sumWeight, dots);
                        float meanGw = centered ? (float) (dots[0] / size) : 0f;
                        Rows.normGradient(g, at, size, w, normed, inverse[r], meanGw, (float) (dots[1] / size), gx);
                    }
                    forWeight[group] = sumWeight;
                    forBias[group] = sumBias;
                }
            });
            float[] gWeight = new float[size];
            float[] gBias = b == null ? null : new float[size];
            for (int group = 0; group < groups; group++) {
                for (int c = 0; c < size; c++) {
                    gWeight[c] += forWeight[group][c];
                }
                for (int c = 0; b != null && c < size; c++) {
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
     * <p>How: for each image, the numbers the window reads are laid out as a table, one row per weight of a filter
     * and one column per place the window stops at; the filters times that table are all the sums at once, as one
     * matrix product. (PyTorch does the same.)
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
        int batch = x.size(0);
        int channels = x.size(1);
        int outHeight = outSize(x.size(2), weight.size(2), stride, padding);
        int outWidth = outSize(x.size(3), weight.size(3), stride, padding);
        int places = outHeight * outWidth;
        int rowLength = channels * weight.size(2) * weight.size(3);
        Windows windows = new Windows(channels, x.size(2), x.size(3), weight.size(2), weight.size(3), stride, padding,
                                      outHeight, outWidth);
        float[] in = x.data();
        float[] b = bias == null ? null : bias.data();
        // For each image, a table with one row per weight of a filter and one column per place the window stops
        // at. The filters, a table (out, weights per filter), times that table give the image's result directly.
        float[] columns = new float[batch * rowLength * places];
        float[] out = new float[batch * outChannels * places];
        Matrix filters = new Matrix(weight.data(), outChannels, rowLength);
        images(batch, image -> {
            windows.copy(in, image, columns, image * rowLength * places);
            filters.timesInto(Matrix.part(columns, image * rowLength * places, rowLength, places), out,
                              image * outChannels * places, true);
            for (int o = 0; b != null && o < outChannels; o++) {
                int at = (image * outChannels + o) * places;
                for (int p = at; p < at + places; p++) {
                    out[p] += b[o];
                }
            }
        });
        boolean forX = x.requiresGrad();
        boolean forWeight = weight.requiresGrad();
        Tensor[] parents = bias == null ? new Tensor[] {x, weight} : new Tensor[] {x, weight, bias};
        return Tensor.result(out, Shape.of(batch, outChannels, outHeight, outWidth), parents, g -> {
            float[] gx = forX ? new float[in.length] : null;
            float[][] perImage = new float[batch][];
            images(batch, image -> {
                Matrix gImage = Matrix.part(g, image * outChannels * places, outChannels, places);
                Matrix columnsOfImage = Matrix.part(columns, image * rowLength * places, rowLength, places);
                if (forWeight) {  // gradient of the filters: the result's gradient times the windows
                    perImage[image] = new float[outChannels * rowLength];
                    gImage.timesInto(columnsOfImage.transpose(), perImage[image], 0, true);
                }
                if (forX) {  // gradient of the windows, then each pixel collects from all the windows it was in
                    float[] gColumns = new float[rowLength * places];
                    filters.transpose().timesInto(gImage, gColumns, 0, true);
                    windows.addBack(gColumns, gx, image);
                }
            });
            float[] gWeight = forWeight ? new float[outChannels * rowLength] : null;
            for (int image = 0; forWeight && image < batch; image++) {  // in order: the same with any thread count
                for (int i = 0; i < gWeight.length; i++) {
                    gWeight[i] += perImage[image][i];
                }
            }
            if (bias == null) {
                return new float[][] {gx, gWeight};
            }
            float[] gBias = new float[outChannels];
            for (int o = 0; o < outChannels; o++) {
                double sum = 0;
                for (int image = 0; image < batch; image++) {
                    sum += Rows.sum(g, (image * outChannels + o) * places, places);
                }
                gBias[o] = (float) sum;
            }
            return new float[][] {gx, gWeight, gBias};
        });
    }

    /** Something to do for one image of a batch. */
    private interface PerImage {
        void run(int image);
    }

    /**
     * Runs the work for every image: the images side by side on the threads when there are at least as many images
     * as threads (each image's matrix product then runs on its own thread), otherwise one image after the other
     * (each product on all threads).
     */
    private static void images(int batch, PerImage work) {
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

    /**
     * Where the window of a convolution reads: for every weight of a filter (channel c, row i, column j of the
     * window) and every place the window stops at, one number of the image, or 0 outside it (the padding).
     */
    private record Windows(int channels, int height, int width, int kernelHeight, int kernelWidth, int stride,
                           int padding, int outHeight, int outWidth) {
        /**
         * The table for one image, written from {@code to}: one row per weight (channel after channel, row after
         * row of the window), one column per place. For one weight and one row of places, the numbers lie next to
         * each other in the image (a stride apart), so they are copied as one run.
         */
        void copy(float[] in, int image, float[] columns, int to) {
            int places = outHeight * outWidth;
            for (int c = 0; c < channels; c++) {
                for (int i = 0; i < kernelHeight; i++) {
                    for (int j = 0; j < kernelWidth; j++) {
                        int row = to + ((c * kernelHeight + i) * kernelWidth + j) * places;
                        int first = firstInside(j);
                        int end = endInside(j);
                        for (int oy = 0; oy < outHeight; oy++) {
                            int y = i + oy * stride - padding;  // the image row this weight reads for this row of places
                            if (y < 0 || y >= height || end <= first) {
                                continue;
                            }
                            int from = ((image * channels + c) * height + y) * width - padding + j;
                            int at = row + oy * outWidth;
                            if (stride == 1) {
                                System.arraycopy(in, from + first, columns, at + first, end - first);
                            } else {
                                for (int ox = first; ox < end; ox++) {
                                    columns[at + ox] = in[from + ox * stride];
                                }
                            }
                        }
                    }
                }
            }
        }

        /** The way back: every pixel of image {@code image} collects the gradients of all the windows it was in. */
        void addBack(float[] gColumns, float[] back, int image) {
            int places = outHeight * outWidth;
            for (int c = 0; c < channels; c++) {
                for (int i = 0; i < kernelHeight; i++) {
                    for (int j = 0; j < kernelWidth; j++) {
                        int row = ((c * kernelHeight + i) * kernelWidth + j) * places;
                        int first = firstInside(j);
                        int end = endInside(j);
                        for (int oy = 0; oy < outHeight; oy++) {
                            int y = i + oy * stride - padding;
                            if (y < 0 || y >= height) {
                                continue;
                            }
                            int to = ((image * channels + c) * height + y) * width - padding + j;
                            int at = row + oy * outWidth;
                            for (int ox = first; ox < end; ox++) {
                                back[to + ox * stride] += gColumns[at + ox];
                            }
                        }
                    }
                }
            }
        }

        /** The first place along a row whose window column j lies inside the image. */
        private int firstInside(int j) {
            return padding > j ? (padding - j + stride - 1) / stride : 0;
        }

        /** One past the last place along a row whose window column j lies inside the image. */
        private int endInside(int j) {
            int last = width - 1 + padding - j;
            return last < 0 ? 0 : Math.min(outWidth, last / stride + 1);
        }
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
