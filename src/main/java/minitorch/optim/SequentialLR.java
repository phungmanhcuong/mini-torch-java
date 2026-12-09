package minitorch.optim;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Several schedules one after another: the first until the first milestone, the second from there to the next
 * milestone, and so on (PyTorch: {@code torch.optim.lr_scheduler.SequentialLR}). The usual use is a warm-up followed
 * by the main schedule:
 *
 * <pre>
 * LRScheduler warmup = new LinearLR(optimizer, 0.1, 1.0, 5);
 * LRScheduler main = new CosineAnnealingLR(optimizer, 45);
 * LRScheduler schedule = new SequentialLR(optimizer, List.of(warmup, main), new int[] {5});
 * </pre>
 *
 * At its milestone the next schedule starts from its own epoch 0, with the groups' starting rates. Make all the
 * schedules on the same optimizer; {@link ReduceLROnPlateau} cannot take part.
 */
public class SequentialLR extends LRScheduler {
    private static final String SCHEDULERS = "_schedulers";

    private final List<LRScheduler> schedulers;
    private final int[] milestones;

    public SequentialLR(Optimizer optimizer, List<LRScheduler> schedulers, int[] milestones) {
        super(optimizer);
        checkAll(optimizer, schedulers);
        if (milestones.length != schedulers.size() - 1) {
            throw new IllegalArgumentException(schedulers.size() + " schedules need " + (schedulers.size() - 1)
                                               + " milestones, got " + milestones.length);
        }
        this.schedulers = List.copyOf(schedulers);
        this.milestones = milestones.clone();
        this.lastEpoch = 0;
        for (ParamGroup group : optimizer.paramGroups()) {
            group.setLr(group.get(INITIAL_LR));  // forget the first steps that making the schedules took
        }
        for (LRScheduler scheduler : this.schedulers) {
            scheduler.undo();
        }
        this.schedulers.get(current()).start();
        remember();
    }

    /** Refuses an empty list, a schedule of another optimizer, and ReduceLROnPlateau. */
    static void checkAll(Optimizer optimizer, List<LRScheduler> schedulers) {
        if (schedulers.isEmpty()) {
            throw new IllegalArgumentException("at least one schedule is needed");
        }
        for (LRScheduler scheduler : schedulers) {
            if (scheduler instanceof ReduceLROnPlateau) {
                throw new IllegalArgumentException("ReduceLROnPlateau needs a measured value at every step and "
                                                   + "cannot be combined with other schedules");
            }
            if (scheduler.optimizer != optimizer) {
                throw new IllegalArgumentException("every schedule must be made on the same optimizer");
            }
        }
    }

    /** Which schedule is at work at this epoch: the number of milestones reached. */
    private int current() {
        int index = 0;
        while (index < milestones.length && milestones[index] <= lastEpoch) {
            index++;
        }
        return index;
    }

    @Override
    public void step() {
        lastEpoch++;
        int index = current();
        if (index > 0 && milestones[index - 1] == lastEpoch) {
            schedulers.get(index).restart();
        } else {
            schedulers.get(index).step();
        }
        remember();
    }

    @Override
    void undo() {
        for (LRScheduler scheduler : schedulers) {
            scheduler.undo();
        }
    }

    @Override
    protected double[] rates() {
        throw new UnsupportedOperationException("a SequentialLR cannot be a later part of another SequentialLR "
                                                + "(PyTorch refuses it too)");
    }

    @Override
    protected void save(Map<String, Object> state) {
        state.put(SCHEDULERS, states(schedulers));
    }

    @Override
    protected void load(Map<String, ?> saved) {
        loadAll(schedulers, saved.get(SCHEDULERS));
    }

    static List<Object> states(List<LRScheduler> schedulers) {
        List<Object> all = new ArrayList<>();
        for (LRScheduler scheduler : schedulers) {
            all.add(scheduler.stateDict());
        }
        return all;
    }

    @SuppressWarnings("unchecked")
    static void loadAll(List<LRScheduler> schedulers, Object saved) {
        List<?> all = (List<?>) saved;
        if (all.size() != schedulers.size()) {
            throw new IllegalArgumentException("the saved state has " + all.size() + " schedules, this one "
                                               + schedulers.size());
        }
        for (int i = 0; i < all.size(); i++) {
            schedulers.get(i).loadStateDict((Map<String, ?>) all.get(i));
        }
    }
}
