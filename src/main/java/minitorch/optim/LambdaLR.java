package minitorch.optim;

import java.util.Collections;
import java.util.List;
import java.util.function.IntToDoubleFunction;

/**
 * Each group's rate is its starting rate times what a function gives for the epoch number
 * (PyTorch: {@code torch.optim.lr_scheduler.LambdaLR}):
 *
 * <pre>
 * new LambdaLR(optimizer, epoch -> Math.min(1.0, (epoch + 1) / 10.0));   // a 10-epoch warm-up
 * </pre>
 *
 * The function is not part of the saved state; a resumed schedule uses the one it was made with.
 */
public class LambdaLR extends LRScheduler {
    private final List<IntToDoubleFunction> factors;

    /** The same function for every group. */
    public LambdaLR(Optimizer optimizer, IntToDoubleFunction factor) {
        this(optimizer, Collections.nCopies(optimizer == null ? 0 : optimizer.paramGroups().size(), factor));
    }

    /** One function per group. */
    public LambdaLR(Optimizer optimizer, List<IntToDoubleFunction> factors) {
        super(optimizer);
        if (factors.size() != baseLrs.length) {
            throw new IllegalArgumentException("there are " + factors.size() + " functions for " + baseLrs.length
                                               + " groups");
        }
        this.factors = List.copyOf(factors);
        start();
    }

    @Override
    protected double[] rates() {
        double[] rates = baseLrs.clone();
        for (int g = 0; g < rates.length; g++) {
            rates[g] *= factors.get(g).applyAsDouble(lastEpoch);
        }
        return rates;
    }
}
