package minitorch.nn;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * For each channel of a batch of images: take off the mean, divide by the spread, then scale and shift with two
 * trained weights (PyTorch: {@code torch.nn.BatchNorm2d}). It keeps the numbers between layers in a steady range, so
 * training is faster and less touchy.
 *
 * <p>The two modes differ, and forgetting to switch is a classic mistake:
 * <ul>
 *   <li>Training mode: the mean and the spread are those of the current batch, over the batch and every pixel. The
 *       layer also keeps running numbers: running = (1 - momentum) * running + momentum * this batch's.</li>
 *   <li>Test mode ({@code eval()}): the running numbers are used, so one image gives the same answer whatever else
 *       is in its batch.</li>
 * </ul>
 * As in PyTorch, the batch's own variance divides by the count (n), and the running variance by n - 1.
 */
public class BatchNorm2d extends Module {
    private final Parameter weight;
    private final Parameter bias;
    private final Tensor runningMean;
    private final Tensor runningVar;
    private final Tensor numBatchesTracked;
    private final int channels;
    private final float eps;
    private final float momentum;

    public BatchNorm2d(int numFeatures) {
        this(numFeatures, 1e-5, 0.1);
    }

    public BatchNorm2d(int numFeatures, double eps, double momentum) {
        if (numFeatures < 1) {
            throw new IllegalArgumentException("BatchNorm2d needs at least one channel; got " + numFeatures);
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

    @Override
    public Tensor forward(Tensor x) {
        if (x.dim() != 4 || x.size(1) != channels) {
            throw new IllegalArgumentException("BatchNorm2d(" + channels + ") needs the shape (batch, " + channels
                                               + ", height, width); got " + x.shape());
        }
        Tensor centered;
        Tensor variance;
        if (isTraining()) {
            int count = x.numel() / channels;  // batch * height * width: the numbers of one channel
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
            centered = x.sub(runningMean.reshape(1, channels, 1, 1));
            variance = runningVar.reshape(1, channels, 1, 1);
        }
        return centered.div(variance.add(eps).sqrt())
            .mul(weight.reshape(1, channels, 1, 1)).add(bias.reshape(1, channels, 1, 1));
    }

    /** The mean over the batch and every pixel, for each channel: shape (1, channels, 1, 1). */
    private static Tensor perChannel(Tensor x) {
        return x.mean(0, true).mean(2, true).mean(3, true);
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
