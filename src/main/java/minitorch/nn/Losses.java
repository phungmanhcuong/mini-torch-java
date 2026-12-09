package minitorch.nn;

import java.util.Arrays;
import java.util.function.UnaryOperator;

import minitorch.Shape;
import minitorch.Tensor;

/** The calculations of the losses; {@link Functional} has the public entry points and says what each one is. */
final class Losses {
    /** A value worked out from one number of the input and the number of the target at the same place. */
    interface PerNumber {
        double at(double x, double t);
    }

    private Losses() {
    }

    /** All the values, their mean or their sum. */
    static Tensor reduce(Tensor each, Reduction reduction) {
        switch (reduction) {
            case NONE:
                return each;
            case MEAN:
                return each.mean();
            case SUM:
                return each.sum();
            default:
                throw new IllegalArgumentException("only klDiv knows the reduction " + reduction);
        }
    }

    private static void sameShape(String who, Tensor input, Tensor target) {
        if (!input.shape().equals(target.shape())) {
            throw new IllegalArgumentException(who + " needs two tensors of one shape, got " + input.shape()
                                               + " and " + target.shape());
        }
    }

    private static Tensor weighted(Tensor each, Tensor weight) {
        return weight == null ? each : each.mul(weight);
    }

    /**
     * A loss worked out number by number from the input and a target that is taken as given: {@code slope} is the
     * loss's slope along the input, and no gradient flows to the target.
     */
    private static Tensor against(String who, Tensor input, Tensor target, PerNumber loss, PerNumber slope) {
        sameShape(who, input, target);
        float[] x = input.data();
        float[] t = target.data();
        float[] each = new float[x.length];
        for (int i = 0; i < each.length; i++) {
            each[i] = (float) loss.at(x[i], t[i]);
        }
        return Tensor.result(each, input.shape(), new Tensor[] {input}, g -> {
            float[] back = new float[g.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = (float) (g[i] * slope.at(x[i], t[i]));
            }
            return new float[][] {back};
        });
    }

    static Tensor mse(Tensor input, Tensor target, Reduction reduction) {
        sameShape("mseLoss", input, target);
        Tensor difference = input.sub(target);
        return reduce(difference.mul(difference), reduction);
    }

    static Tensor l1(Tensor input, Tensor target, Reduction reduction) {
        sameShape("l1Loss", input, target);
        return reduce(input.sub(target).abs(), reduction);
    }

    static Tensor smoothL1(Tensor input, Tensor target, double beta, Reduction reduction) {
        sameShape("smoothL1Loss", input, target);
        if (!(beta >= 0)) {
            throw new IllegalArgumentException("smoothL1Loss needs beta >= 0, got " + beta);
        }
        Tensor difference = input.sub(target);
        if (beta == 0) {
            return reduce(difference.abs(), reduction);
        }
        return reduce(Elementwise.apply(difference,
            d -> Math.abs(d) < beta ? 0.5 * d * d / beta : Math.abs(d) - 0.5 * beta,
            (d, y) -> Math.abs(d) < beta ? d / beta : Math.signum(d)), reduction);
    }

    static Tensor huber(Tensor input, Tensor target, double delta, Reduction reduction) {
        sameShape("huberLoss", input, target);
        if (!(delta > 0)) {
            throw new IllegalArgumentException("huberLoss needs delta > 0, got " + delta);
        }
        return reduce(Elementwise.apply(input.sub(target),
            d -> Math.abs(d) <= delta ? 0.5 * d * d : delta * (Math.abs(d) - 0.5 * delta),
            (d, y) -> Math.abs(d) <= delta ? d : delta * Math.signum(d)), reduction);
    }

    static Tensor binaryCrossEntropy(Tensor input, Tensor target, Tensor weight, Reduction reduction) {
        for (float p : input.data()) {
            if (!(p >= 0f && p <= 1f)) {
                throw new IllegalArgumentException("binaryCrossEntropy needs probabilities between 0 and 1, got " + p
                                                   + " (for raw scores use binaryCrossEntropyWithLogits)");
            }
        }
        // PyTorch's two guards: a logarithm is never below -100, and the slope's divisor never below 1e-12
        Tensor each = against("binaryCrossEntropy", input, target,
            (x, t) -> -(t * Math.max(Math.log(x), -100.0) + (1.0 - t) * Math.max(Math.log(1.0 - x), -100.0)),
            (x, t) -> (x - t) / Math.max(x * (1.0 - x), 1e-12));
        return reduce(weighted(each, weight), reduction);
    }

    /**
     * With p = posWeight (1 when there is none): (1 - t) * x + (1 + (p - 1) * t) * log(1 + e^-x), where
     * log(1 + e^-x) is worked out as max(-x, 0) + log(1 + e^-|x|) so that nothing overflows. The slope along x is
     * (1 - t) - (1 + (p - 1) * t) * sigmoid(-x).
     */
    static Tensor binaryCrossEntropyWithLogits(Tensor input, Tensor target, Tensor weight, Tensor posWeight,
                                               Reduction reduction) {
        sameShape("binaryCrossEntropyWithLogits", input, target);
        float[] x = input.data();
        float[] t = target.data();
        float[] scale = new float[x.length];  // 1 + (p - 1) * t, with p repeated to the input's shape
        Arrays.fill(scale, 1f);
        if (posWeight != null) {
            Tensor repeated = Tensor.zeros(input.shape()).add(posWeight);
            if (!repeated.shape().equals(input.shape())) {
                throw new IllegalArgumentException("posWeight of shape " + posWeight.shape()
                                                   + " does not fit the input " + input.shape());
            }
            for (int i = 0; i < scale.length; i++) {
                scale[i] = 1f + (repeated.data()[i] - 1f) * t[i];
            }
        }
        float[] each = new float[x.length];
        for (int i = 0; i < each.length; i++) {
            each[i] = (float) ((1.0 - t[i]) * x[i] + scale[i] * logOnePlusExp(-x[i]));
        }
        Tensor loss = Tensor.result(each, input.shape(), new Tensor[] {input}, g -> {
            float[] back = new float[g.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = (float) (g[i] * ((1.0 - t[i]) - scale[i] * sigmoid(-x[i])));
            }
            return new float[][] {back};
        });
        return reduce(weighted(loss, weight), reduction);
    }

    private static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    private static double logOnePlusExp(double x) {
        return Math.max(x, 0.0) + Math.log1p(Math.exp(-Math.abs(x)));
    }

    /** What the rows of a class-number loss share: the right classes, and each row's weight (0 when left out). */
    private record Rows(int[] right, float[] rowWeight, double weightSum) {
    }

    private static Rows rows(String who, Tensor scores, int[] targets, Tensor weight, int ignoreIndex) {
        if (scores.dim() != 2 || scores.size(0) != targets.length) {
            throw new IllegalArgumentException(who + " needs the shape (rows, classes) or (rows, classes, ...) and one "
                                               + "target per place; got " + scores.shape() + " and "
                                               + targets.length + " targets");
        }
        int classes = scores.size(1);
        if (weight != null && (weight.dim() != 1 || weight.size(0) != classes)) {
            throw new IllegalArgumentException(who + " needs one weight per class (" + classes + "); got "
                                               + weight.shape());
        }
        float[] rowWeight = new float[targets.length];
        double weightSum = 0;
        for (int r = 0; r < targets.length; r++) {
            if (targets[r] == ignoreIndex) {
                continue;
            }
            if (targets[r] < 0 || targets[r] >= classes) {
                throw new IndexOutOfBoundsException("target " + targets[r] + " in row " + r + ", but there are "
                                                    + classes + " classes");
            }
            rowWeight[r] = weight == null ? 1f : weight.data()[targets[r]];
            weightSum += rowWeight[r];
        }
        return new Rows(targets.clone(), rowWeight, weightSum);
    }

    /**
     * Scores of shape (N, C, d1, d2, ...) as rows: (N * d1 * d2 * ..., C), the classes last, in the order of the
     * targets (N, d1, d2, ...). A result per row goes back to (N, d1, d2, ...) with {@link #places}.
     */
    private static Tensor classesLast(Tensor scores) {
        int[] order = new int[scores.dim()];
        order[0] = 0;
        for (int axis = 2; axis < order.length; axis++) {
            order[axis - 1] = axis;
        }
        order[order.length - 1] = 1;
        return scores.permute(order).reshape(-1, scores.size(1));
    }

    /** The shape (N, d1, d2, ...) of scores (N, C, d1, d2, ...): one place per target. */
    private static int[] places(Tensor scores) {
        int[] sizes = scores.shape().sizes();
        int[] shape = new int[sizes.length - 1];
        shape[0] = sizes[0];
        System.arraycopy(sizes, 2, shape, 1, sizes.length - 2);
        return shape;
    }

    /** A loss of class scores (N, C, d1, ...) worked out as rows, and its per-place values put back in shape. */
    private static Tensor overPlaces(Tensor scores, Reduction reduction, UnaryOperator<Tensor> loss) {
        Tensor result = loss.apply(classesLast(scores));
        return reduction == Reduction.NONE ? result.reshape(places(scores)) : result;
    }

    static Tensor nll(Tensor logProbabilities, int[] targets, Tensor weight, int ignoreIndex, Reduction reduction) {
        if (logProbabilities.dim() > 2) {
            return overPlaces(logProbabilities, reduction, rows -> nll(rows, targets, weight, ignoreIndex, reduction));
        }
        Rows rows = rows("nllLoss", logProbabilities, targets, weight, ignoreIndex);
        return nll(logProbabilities, rows, reduction);
    }

    /**
     * Per row: -weight of the right class * the input at the right class. The mean divides the sum by the sum of
     * the rows' weights, not by the number of rows, as in PyTorch; with no row counted that is 0 / 0, a NaN.
     */
    private static Tensor nll(Tensor logProbabilities, Rows rows, Reduction reduction) {
        if (reduction == Reduction.BATCH_MEAN) {
            throw new IllegalArgumentException("only klDiv knows the reduction " + reduction);
        }
        float[] x = logProbabilities.data();
        int count = rows.right().length;
        int classes = logProbabilities.size(1);
        float[] each = new float[count];
        double total = 0;
        for (int r = 0; r < count; r++) {
            if (rows.rowWeight()[r] != 0f) {
                each[r] = -rows.rowWeight()[r] * x[r * classes + rows.right()[r]];
                total += each[r];
            }
        }
        boolean all = reduction == Reduction.NONE;
        double divisor = reduction == Reduction.MEAN ? rows.weightSum() : 1.0;
        float[] out = all ? each : new float[] {(float) (total / divisor)};
        return Tensor.result(out, all ? Shape.of(count) : Shape.of(), new Tensor[] {logProbabilities}, g -> {
            float[] back = new float[x.length];
            for (int r = 0; r < count; r++) {
                if (rows.rowWeight()[r] != 0f) {
                    back[r * classes + rows.right()[r]] = (float) (-rows.rowWeight()[r] * g[all ? r : 0] / divisor);
                }
            }
            return new float[][] {back};
        });
    }

    /**
     * Cross-entropy with class weights, label smoothing and a choice of reduction. With lp the log-softmax of the
     * scores, w the class weights and e the smoothing: a row's loss is (1 - e) * (-w[right] * lp[right])
     * + e / classes * (-sum over the classes of w[c] * lp[c]); the mean divides both parts by the sum of w[right]
     * over the rows that count. That is PyTorch's formula.
     */
    static Tensor crossEntropy(Tensor scores, int[] targets, Tensor weight, int ignoreIndex, Reduction reduction,
                               double labelSmoothing) {
        smoothing(labelSmoothing);
        if (scores.dim() > 2) {
            return overPlaces(scores, reduction,
                              rows -> crossEntropy(rows, targets, weight, ignoreIndex, reduction, labelSmoothing));
        }
        Rows rows = rows("crossEntropy", scores, targets, weight, ignoreIndex);
        Tensor logProbabilities = scores.logSoftmax(1);
        Tensor right = nll(logProbabilities, rows, reduction);
        if (labelSmoothing == 0.0) {
            return right;
        }
        float[] counted = new float[targets.length];
        for (int r = 0; r < counted.length; r++) {
            counted[r] = targets[r] == ignoreIndex ? 0f : 1f;
        }
        Tensor everyClass = weighted(logProbabilities, weight).sum(1).neg().mul(new Tensor(counted, counted.length));
        Tensor spread = reduction == Reduction.NONE ? everyClass : everyClass.sum();
        if (reduction == Reduction.MEAN) {
            spread = spread.div(rows.weightSum());
        }
        return right.mul(1.0 - labelSmoothing).add(spread.mul(labelSmoothing / scores.size(1)));
    }

    /**
     * Cross-entropy against a probability for every class, not one right class: per row, -sum of
     * w[c] * target[c] * lp[c]. The mean divides by the number of rows. Label smoothing mixes the target with the
     * even spread: target * (1 - e) + e / classes.
     */
    static Tensor crossEntropy(Tensor scores, Tensor probabilities, Tensor weight, Reduction reduction,
                               double labelSmoothing) {
        smoothing(labelSmoothing);
        sameShape("crossEntropy with probabilities", scores, probabilities);
        if (scores.dim() > 2) {
            Tensor target = classesLast(probabilities);
            return overPlaces(scores, reduction,
                              rows -> crossEntropy(rows, target, weight, reduction, labelSmoothing));
        }
        if (scores.dim() != 2) {
            throw new IllegalArgumentException("crossEntropy needs scores of shape (rows, classes) or (rows, classes, "
                                               + "...); got " + scores.shape());
        }
        Tensor target = labelSmoothing == 0.0 ? probabilities
            : probabilities.mul(1.0 - labelSmoothing).add(labelSmoothing / scores.size(1));
        return reduce(weighted(scores.logSoftmax(1).mul(target), weight).sum(1).neg(), reduction);
    }

    private static void smoothing(double labelSmoothing) {
        if (!(labelSmoothing >= 0.0 && labelSmoothing <= 1.0)) {
            throw new IllegalArgumentException("label smoothing must be between 0 and 1, got " + labelSmoothing);
        }
    }

    static Tensor klDiv(Tensor input, Tensor target, Reduction reduction, boolean logTarget) {
        Tensor each = logTarget
            ? against("klDiv", input, target, (x, t) -> Math.exp(t) * (t - x), (x, t) -> -Math.exp(t))
            : against("klDiv", input, target, (x, t) -> t > 0 ? t * (Math.log(t) - x) : 0.0, (x, t) -> -t);
        if (reduction == Reduction.BATCH_MEAN) {
            if (input.dim() == 0) {
                throw new IllegalArgumentException("BATCH_MEAN needs an axis of rows; the input is one number");
            }
            return each.sum().div(input.size(0));
        }
        return reduce(each, reduction);
    }

    /** 1 where the label is 1, else 0 (first); 1 where the label is -1, else 0 (second). */
    private static Tensor[] sides(Tensor labels) {
        float[] y = labels.data();
        float[] same = new float[y.length];
        float[] other = new float[y.length];
        for (int i = 0; i < y.length; i++) {
            same[i] = y[i] == 1f ? 1f : 0f;
            other[i] = y[i] == -1f ? 1f : 0f;
        }
        return new Tensor[] {new Tensor(same, labels.shape()), new Tensor(other, labels.shape())};
    }

    static Tensor cosineEmbedding(Tensor first, Tensor second, Tensor labels, double margin, Reduction reduction) {
        sameShape("cosineEmbeddingLoss", first, second);
        if (first.dim() != 2 || labels.dim() != 1 || labels.size(0) != first.size(0)) {
            throw new IllegalArgumentException("cosineEmbeddingLoss needs two inputs of shape (rows, numbers) and one "
                                               + "label per row; got " + first.shape() + " and " + labels.shape());
        }
        Tensor[] sides = sides(labels);
        // PyTorch adds 1e-12 to each squared length, so a row of zeros divides safely
        Tensor lengths = first.mul(first).sum(1).add(1e-12).mul(second.mul(second).sum(1).add(1e-12)).sqrt();
        Tensor cosine = first.mul(second).sum(1).div(lengths);
        Tensor each = cosine.neg().add(1.0).mul(sides[0]).add(cosine.sub(margin).relu().mul(sides[1]));
        return reduce(each, reduction);
    }

    static Tensor marginRanking(Tensor first, Tensor second, Tensor labels, double margin, Reduction reduction) {
        sameShape("marginRankingLoss", first, second);
        sameShape("marginRankingLoss", first, labels);
        return reduce(first.sub(second).mul(labels).neg().add(margin).relu(), reduction);
    }
}
