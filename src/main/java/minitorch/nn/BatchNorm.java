package minitorch.nn;

import java.util.Arrays;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * What BatchNorm1d and BatchNorm2d share: per channel (axis 1), take off the mean and divide by the spread, then
 * scale and shift with two trained weights. In training mode the mean and the spread are the batch's, over every
 * axis but the channels, and the layer keeps running numbers: running = (1 - momentum) * running + momentum * the
 * batch's. In test mode ({@code eval()}) the running numbers are used. As in PyTorch, the batch's own variance
 * divides by the count (n), and the running variance by n - 1.
 */
abstract class BatchNorm extends Module {
    private final Parameter weight;
    private final Parameter bias;
    private final Tensor runningMean;
    private final Tensor runningVar;
    private final Tensor numBatchesTracked;
    private final int channels;
    private final float eps;
    private final float momentum;

    BatchNorm(int numFeatures, double eps, double momentum) {
        if (numFeatures < 1) {
            throw new IllegalArgumentException(getClass().getSimpleName() + " needs at least one channel; got "
                                               + numFeatures);
        }
        channels = numFeatures;
        weight = registerParameter("weight", new Parameter(Torch.ones(numFeatures)));
        bias = registerParameter("bias", new Parameter(Torch.zeros(numFeatures)));
        runningMean = registerBuffer("running_mean", Torch.zeros(numFeatures));
        runningVar = registerBuffer("running_var", Torch.ones(numFeatures));
        numBatchesTracked = registerBuffer("num_batches_tracked", Tensor.scalar(0f));
        this.eps = (float) eps;
        this.momentum = (float) momentum;
    }

    /** True when the layer takes inputs with this many axes. */
    abstract boolean takes(int rank);

    /** The shape the layer takes, in words, for the error message. */
    abstract String expected(int channels);

    @Override
    public Tensor forward(Tensor x) {
        if (!takes(x.dim()) || x.size(1) != channels) {
            throw new IllegalArgumentException(getClass().getSimpleName() + "(" + channels + ") needs the shape "
                                               + expected(channels) + "; got " + x.shape());
        }
        int[] perChannel = new int[x.dim()];
        Arrays.fill(perChannel, 1);
        perChannel[1] = channels;
        Tensor centered;
        Tensor variance;
        if (isTraining()) {
            int count = x.numel() / channels;  // the numbers of one channel
            if (count < 2) {
                throw new IllegalArgumentException("training BatchNorm needs more than one number per channel; got "
                                                   + x.shape());
            }
            Tensor mean = perChannel(x);
            centered = x.sub(mean);
            variance = perChannel(centered.mul(centered));
            float[] batchMean = mean.data();
            float[] batchVar = variance.data();
            float[] runMean = runningMean.data();
            float[] runVar = runningVar.data();
            for (int c = 0; c < channels; c++) {  // plain numbers: the running values take no part in gradients
                runMean[c] = (1f - momentum) * runMean[c] + momentum * batchMean[c];
                runVar[c] = (1f - momentum) * runVar[c] + momentum * batchVar[c] * count / (count - 1);
            }
            numBatchesTracked.data()[0] += 1f;
        } else {
            centered = x.sub(runningMean.reshape(perChannel));
            variance = runningVar.reshape(perChannel);
        }
        return centered.div(variance.add(eps).sqrt()).mul(weight.reshape(perChannel)).add(bias.reshape(perChannel));
    }

    /** The mean over every axis but the channels: the shape (1, channels, 1, ...). */
    private static Tensor perChannel(Tensor x) {
        Tensor mean = x.mean(0, true);
        for (int axis = 2; axis < x.dim(); axis++) {
            mean = mean.mean(axis, true);
        }
        return mean;
    }

    public Parameter weight() {
        return weight;
    }

    public Parameter bias() {
        return bias;
    }

    public Tensor runningMean() {
        return runningMean;
    }

    public Tensor runningVar() {
        return runningVar;
    }
}
