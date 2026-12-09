package minitorch.optim;

import java.util.List;

/**
 * One rise and one long fall of the rate over a whole training run, counted in batches: call {@link #step()} after
 * every batch (PyTorch: {@code torch.optim.lr_scheduler.OneCycleLR}). The rate starts at maxLr / divFactor, climbs
 * to maxLr during the first {@code pctStart} of the steps, and falls to (maxLr / divFactor) / finalDivFactor at the
 * end. With {@code cycleMomentum}, the momentum (for Adam and its family: beta1) moves the other way, from
 * maxMomentum down to baseMomentum and back, so the steps are steadier while the rate is small.
 *
 * <p>With {@code threePhase}, the rate climbs, falls back to its start in the same number of steps, and then falls
 * to its lowest value. Stepping more than {@code totalSteps} times is refused, as in PyTorch. The schedule keeps
 * each group's "initial_lr", "max_lr", "min_lr", "max_momentum" and "base_momentum" among the group's settings.
 */
public class OneCycleLR extends LRScheduler {
    private static final String MAX_LR = "max_lr";
    private static final String MIN_LR = "min_lr";
    private static final String MAX_MOMENTUM = "max_momentum";
    private static final String BASE_MOMENTUM = "base_momentum";

    /** One part of the cycle: where it ends, and between which of the group's settings the rate and momentum move. */
    private record Phase(double endStep, String startLr, String endLr, String startMomentum, String endMomentum) {
    }

    private final int totalSteps;
    private final boolean cosine;
    private final String momentumName;
    private final List<Phase> phases;

    /** PyTorch's defaults: 30% rise, cosine curves, momentum from 0.95 to 0.85 and back, divFactor 25 and 10,000. */
    public OneCycleLR(Optimizer optimizer, double maxLr, int totalSteps) {
        this(optimizer, new double[] {maxLr}, totalSteps, 0.3, "cos", true, 0.85, 0.95, 25.0, 1e4, false);
    }

    /**
     * Every setting, in PyTorch's order (without epochs and steps_per_epoch: give their product as totalSteps).
     *
     * @param maxLrs         the highest rate: one number for all groups, or one per group
     * @param annealStrategy "cos" or "linear"
     */
    public OneCycleLR(Optimizer optimizer, double[] maxLrs, int totalSteps, double pctStart, String annealStrategy,
                      boolean cycleMomentum, double baseMomentum, double maxMomentum, double divFactor,
                      double finalDivFactor, boolean threePhase) {
        super(optimizer);
        List<ParamGroup> groups = optimizer.paramGroups();
        if (totalSteps < 1 || !(pctStart >= 0 && pctStart <= 1)) {
            throw new IllegalArgumentException("the steps must be at least 1 and the share of the rise from 0 to 1; "
                                               + "got " + totalSteps + ", " + pctStart);
        }
        if (!annealStrategy.equals("cos") && !annealStrategy.equals("linear")) {
            throw new IllegalArgumentException("the curve must be \"cos\" or \"linear\", got " + annealStrategy);
        }
        if (maxLrs.length != 1 && maxLrs.length != groups.size()) {
            throw new IllegalArgumentException("there are " + maxLrs.length + " highest rates for " + groups.size()
                                               + " groups");
        }
        this.totalSteps = totalSteps;
        this.cosine = annealStrategy.equals("cos");
        this.momentumName = cycleMomentum ? momentumName(groups.get(0)) : null;
        double rise = pctStart * totalSteps;
        this.phases = threePhase
            ? List.of(new Phase(rise - 1, INITIAL_LR, MAX_LR, MAX_MOMENTUM, BASE_MOMENTUM),
                      new Phase(2 * rise - 2, MAX_LR, INITIAL_LR, BASE_MOMENTUM, MAX_MOMENTUM),
                      new Phase(totalSteps - 1.0, INITIAL_LR, MIN_LR, MAX_MOMENTUM, MAX_MOMENTUM))
            : List.of(new Phase(rise - 1, INITIAL_LR, MAX_LR, MAX_MOMENTUM, BASE_MOMENTUM),
                      new Phase(totalSteps - 1.0, MAX_LR, MIN_LR, BASE_MOMENTUM, MAX_MOMENTUM));
        for (int g = 0; g < groups.size(); g++) {
            ParamGroup group = groups.get(g);
            double highest = maxLrs[maxLrs.length == 1 ? 0 : g];
            baseLrs[g] = highest / divFactor;
            group.set(INITIAL_LR, baseLrs[g]);
            group.set(MAX_LR, highest);
            group.set(MIN_LR, baseLrs[g] / finalDivFactor);
            if (momentumName != null) {
                group.set(momentumName, maxMomentum);
                group.set(MAX_MOMENTUM, maxMomentum);
                group.set(BASE_MOMENTUM, baseMomentum);
            }
        }
        start();
    }

    private static String momentumName(ParamGroup group) {
        if (group.has("beta1")) {
            return "beta1";
        }
        if (group.has("momentum")) {
            return "momentum";
        }
        throw new IllegalArgumentException("this optimizer has neither momentum nor beta1; make the schedule with "
                                           + "cycleMomentum false");
    }

    /** From start to end as {@code part} goes from 0 to 1. */
    private double between(double start, double end, double part) {
        return cosine ? end + (start - end) / 2.0 * (Math.cos(Math.PI * part) + 1) : (end - start) * part + start;
    }

    @Override
    protected double[] rates() {
        if (lastEpoch > totalSteps) {
            throw new IllegalStateException("stepped " + lastEpoch + " times; the cycle was made for " + totalSteps);
        }
        List<ParamGroup> groups = optimizer.paramGroups();
        double[] rates = new double[groups.size()];
        double startStep = 0.0;
        Phase phase = phases.get(0);
        for (int i = 1; i < phases.size() && lastEpoch > phase.endStep(); i++) {
            startStep = phase.endStep();
            phase = phases.get(i);
        }
        double part = (lastEpoch - startStep) / (phase.endStep() - startStep);
        for (int g = 0; g < rates.length; g++) {
            ParamGroup group = groups.get(g);
            rates[g] = between(group.get(phase.startLr()), group.get(phase.endLr()), part);
            if (momentumName != null) {
                group.set(momentumName, between(group.get(phase.startMomentum()), group.get(phase.endMomentum()), part));
            }
        }
        return rates;
    }
}
