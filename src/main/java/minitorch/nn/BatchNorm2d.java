package minitorch.nn;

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
public class BatchNorm2d extends BatchNorm {
    public BatchNorm2d(int numFeatures) {
        this(numFeatures, 1e-5, 0.1);
    }

    public BatchNorm2d(int numFeatures, double eps, double momentum) {
        super(numFeatures, eps, momentum);
    }

    @Override
    boolean takes(int rank) {
        return rank == 4;
    }

    @Override
    String expected(int channels) {
        return "(batch, " + channels + ", height, width)";
    }
}
