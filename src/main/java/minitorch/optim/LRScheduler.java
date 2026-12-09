package minitorch.optim;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Changes an optimizer's learning rates as training goes on (PyTorch: {@code torch.optim.lr_scheduler.LRScheduler}).
 * Make it after the optimizer and call {@link #step()} once per epoch (or once per batch, for the schedules that
 * count batches, such as {@link OneCycleLR}), after the optimizer's own steps:
 *
 * <pre>
 * Optimizer optimizer = new SGD(model.parameters(), 0.1, 0.9);
 * LRScheduler schedule = new CosineAnnealingLR(optimizer, 50);
 * for (int epoch = 0; epoch &lt; 50; epoch++) {
 *     ... train one epoch ...
 *     schedule.step();
 * }
 * </pre>
 *
 * As in PyTorch, making a schedule already sets the rates for epoch 0, and every group of the optimizer gets the
 * rate it started with as the setting {@code "initial_lr"}. Most schedules work from the group's rate as it is now,
 * so a rate changed by hand, or by a second schedule on the same optimizer, is carried on. A group added to the
 * optimizer after the schedule was made is refused at the next step (PyTorch refuses it for some schedules only).
 *
 * <p>To stop and resume: make the optimizer and the schedule as before, then load the optimizer's saved state, then
 * the schedule's ({@link #stateDict()}, {@link #loadStateDict}). The saved state holds the counters and rates, not
 * the schedule's own settings (step size, gamma, ...), which come from the constructor; PyTorch saves those too.
 */
public abstract class LRScheduler {
    static final String INITIAL_LR = "initial_lr";
    private static final String LAST_EPOCH = "last_epoch";
    private static final String STEP_COUNT = "_step_count";
    private static final String BASE_LRS = "base_lrs";
    private static final String LAST_LR = "_last_lr";

    protected final Optimizer optimizer;
    /** Each group's starting rate (PyTorch: {@code base_lrs}). */
    protected final double[] baseLrs;
    /** How many times step() has been called since the schedule was made (PyTorch: {@code last_epoch}). */
    protected int lastEpoch = -1;
    private int stepCount;
    private boolean initial;
    private double[] lastLr;

    protected LRScheduler(Optimizer optimizer) {
        if (optimizer == null) {
            throw new IllegalArgumentException("a schedule needs an optimizer");
        }
        this.optimizer = optimizer;
        List<ParamGroup> groups = optimizer.paramGroups();
        baseLrs = new double[groups.size()];
        for (int g = 0; g < baseLrs.length; g++) {
            if (!groups.get(g).has(INITIAL_LR)) {
                groups.get(g).set(INITIAL_LR, groups.get(g).lr());
            }
            baseLrs[g] = groups.get(g).get(INITIAL_LR);
        }
        lastLr = currentRates();
    }

    /** Sets the rates for epoch 0. Every schedule calls this as the last line of its constructor. */
    protected final void start() {
        stepCount = 0;
        initial = true;
        step();
        initial = false;
    }

    /** Moves on by one epoch and sets every group's rate. */
    public void step() {
        if (optimizer.paramGroups().size() != baseLrs.length) {
            throw new IllegalStateException("the optimizer has " + optimizer.paramGroups().size() + " groups now, "
                                            + "the schedule was made for " + baseLrs.length);
        }
        stepCount++;
        advance();
        apply(rates());
    }

    /** Counts one more epoch. */
    protected void advance() {
        lastEpoch++;
    }

    /** Each group's rate for the epoch {@link #lastEpoch} (PyTorch: {@code get_lr()}). */
    protected abstract double[] rates();

    /** Each group's rate when the schedule starts again from epoch 0 inside a {@link SequentialLR}. */
    protected double[] ratesAtRestart() {
        return rates();
    }

    /** Starts again from epoch 0 (what PyTorch's SequentialLR does when it switches to its next schedule). */
    final void restart() {
        lastEpoch = 0;
        apply(ratesAtRestart());
    }

    /** Takes back the epoch that making the schedule counted (PyTorch: {@code recursive_undo}). */
    void undo() {
        lastEpoch--;
    }

    /** Whether this is the step that the constructor takes. */
    protected final boolean isInitial() {
        return initial;
    }

    /** The rates the optimizer's groups have now. */
    protected final double[] currentRates() {
        List<ParamGroup> groups = optimizer.paramGroups();
        double[] rates = new double[groups.size()];
        for (int g = 0; g < rates.length; g++) {
            rates[g] = groups.get(g).lr();
        }
        return rates;
    }

    /** The rates now, each times {@code factor}. */
    protected final double[] scaled(double factor) {
        double[] rates = currentRates();
        for (int g = 0; g < rates.length; g++) {
            rates[g] *= factor;
        }
        return rates;
    }

    /** The starting rates, each times {@code factor}. */
    protected final double[] baseScaled(double factor) {
        double[] rates = baseLrs.clone();
        for (int g = 0; g < rates.length; g++) {
            rates[g] *= factor;
        }
        return rates;
    }

    /** Gives every group its rate. */
    protected final void apply(double[] rates) {
        List<ParamGroup> groups = optimizer.paramGroups();
        for (int g = 0; g < rates.length; g++) {
            groups.get(g).setLr(rates[g]);
        }
        lastLr = rates.clone();
    }

    /** Notes the optimizer's rates as the last ones set (for schedules that hand the work to other schedules). */
    final void remember() {
        lastLr = currentRates();
    }

    /** The rate of each group, as last set by this schedule (PyTorch: {@code get_last_lr()}). */
    public double[] getLastLr() {
        return lastLr.clone();
    }

    /** How many epochs have passed (PyTorch: {@code last_epoch}). */
    public int lastEpoch() {
        return lastEpoch;
    }

    /**
     * The schedule's counters and rates as plain values, under PyTorch's names: "last_epoch", "_step_count",
     * "base_lrs", "_last_lr", and what the kind of schedule adds (PyTorch: {@code state_dict()}).
     */
    public Map<String, Object> stateDict() {
        Map<String, Object> state = new LinkedHashMap<>();
        state.put(LAST_EPOCH, (long) lastEpoch);
        state.put(STEP_COUNT, (long) stepCount);
        state.put(BASE_LRS, list(baseLrs));
        state.put(LAST_LR, list(lastLr));
        save(state);
        return state;
    }

    /** Puts back what {@link #stateDict()} gave. Load the optimizer's state first. */
    public void loadStateDict(Map<String, ?> saved) {
        try {
            // PyTorch's ReduceLROnPlateau saves neither base_lrs nor _step_count: keep the ones there are then
            double[] base = saved.containsKey(BASE_LRS) ? array(saved.get(BASE_LRS)) : baseLrs.clone();
            double[] last = array(saved.get(LAST_LR));
            if (base.length != baseLrs.length || last.length != baseLrs.length) {
                throw new IllegalArgumentException("the saved schedule is for " + base.length + " groups, this one "
                                                   + "for " + baseLrs.length);
            }
            System.arraycopy(base, 0, baseLrs, 0, base.length);
            lastLr = last;
            lastEpoch = ((Number) saved.get(LAST_EPOCH)).intValue();
            if (saved.containsKey(STEP_COUNT)) {
                stepCount = ((Number) saved.get(STEP_COUNT)).intValue();
            }
            load(saved);
        } catch (ClassCastException | NullPointerException e) {
            throw new IllegalArgumentException("this is not this schedule's saved state", e);
        }
    }

    /** Adds what this kind of schedule remembers besides the counters. */
    protected void save(Map<String, Object> state) {
    }

    /** Takes back what {@link #save} added. */
    protected void load(Map<String, ?> saved) {
    }

    static List<Object> list(double[] values) {
        List<Object> all = new ArrayList<>();
        for (double value : values) {
            all.add(value);
        }
        return all;
    }

    static double[] array(Object values) {
        List<?> all = (List<?>) values;
        double[] out = new double[all.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = ((Number) all.get(i)).doubleValue();
        }
        return out;
    }
}
