package minitorch.optim;

import java.util.Map;

/**
 * The cosine fall of {@link CosineAnnealingLR}, started again from the top every time it reaches the bottom
 * (PyTorch: {@code torch.optim.lr_scheduler.CosineAnnealingWarmRestarts}). The first fall takes {@code t0} epochs,
 * each next one {@code tMult} times as long as the one before:
 *
 * <pre>
 * rate = etaMin + (start - etaMin) * (1 + cos(pi * epochsSinceRestart / lengthOfThisFall)) / 2
 * </pre>
 *
 * Not supported: PyTorch's {@code step(epoch)} with a part of an epoch.
 */
public class CosineAnnealingWarmRestarts extends LRScheduler {
    private final int t0;
    private final int tMult;
    private final double etaMin;
    private int tCur = -1;
    private int tI;

    /** Falls of the same length, down to 0: PyTorch's defaults. */
    public CosineAnnealingWarmRestarts(Optimizer optimizer, int t0) {
        this(optimizer, t0, 1, 0.0);
    }

    public CosineAnnealingWarmRestarts(Optimizer optimizer, int t0, int tMult, double etaMin) {
        super(optimizer);
        if (t0 < 1 || tMult < 1) {
            throw new IllegalArgumentException("the first length and the multiplier must be at least 1: " + t0
                                               + ", " + tMult);
        }
        this.t0 = t0;
        this.tMult = tMult;
        this.etaMin = etaMin;
        this.tI = t0;
        start();
    }

    @Override
    protected void advance() {
        if (lastEpoch < 0) {
            tI = t0;
            tCur = 0;
        } else {
            tCur++;
            if (tCur >= tI) {
                tCur %= tI;
                tI *= tMult;
            }
        }
        lastEpoch++;
    }

    @Override
    protected double[] rates() {
        double[] rates = baseLrs.clone();
        for (int g = 0; g < rates.length; g++) {
            rates[g] = etaMin + (rates[g] - etaMin) * (1 + Math.cos(Math.PI * tCur / tI)) / 2;
        }
        return rates;
    }

    @Override
    protected void save(Map<String, Object> state) {
        state.put("T_cur", (long) tCur);
        state.put("T_i", (long) tI);
    }

    @Override
    protected void load(Map<String, ?> saved) {
        tCur = ((Number) saved.get("T_cur")).intValue();
        tI = ((Number) saved.get("T_i")).intValue();
    }
}
