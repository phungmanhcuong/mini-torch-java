package minitorch.nn;

/**
 * BatchNorm for rows of numbers (batch, features) or for sequences (batch, channels, length)
 * (PyTorch: {@code torch.nn.BatchNorm1d}). Each feature (channel) is normalized over the batch, and over the length
 * when there is one; the two modes and the running numbers work as in {@link BatchNorm2d}.
 */
public class BatchNorm1d extends BatchNorm {
    public BatchNorm1d(int numFeatures) {
        this(numFeatures, 1e-5, 0.1);
    }

    public BatchNorm1d(int numFeatures, double eps, double momentum) {
        super(numFeatures, eps, momentum);
    }

    @Override
    boolean takes(int rank) {
        return rank == 2 || rank == 3;
    }

    @Override
    String expected(int channels) {
        return "(batch, " + channels + ") or (batch, " + channels + ", length)";
    }
}
