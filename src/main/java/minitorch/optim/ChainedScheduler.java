package minitorch.optim;

import java.util.List;
import java.util.Map;

/**
 * Several schedules at once: every {@link #step()} steps each of them in turn, so their effects multiply
 * (PyTorch: {@code torch.optim.lr_scheduler.ChainedScheduler}). Make all of them on the same optimizer;
 * {@link ReduceLROnPlateau} cannot take part.
 */
public class ChainedScheduler extends LRScheduler {
    private static final String SCHEDULERS = "_schedulers";

    private final List<LRScheduler> schedulers;

    public ChainedScheduler(List<LRScheduler> schedulers) {
        super(schedulers.isEmpty() ? null : schedulers.get(0).optimizer);
        SequentialLR.checkAll(optimizer, schedulers);
        this.schedulers = List.copyOf(schedulers);
    }

    @Override
    public void step() {
        for (LRScheduler scheduler : schedulers) {
            scheduler.step();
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
        throw new UnsupportedOperationException("a ChainedScheduler cannot be a later part of a SequentialLR "
                                                + "(PyTorch refuses it too)");
    }

    @Override
    protected void save(Map<String, Object> state) {
        state.put(SCHEDULERS, SequentialLR.states(schedulers));
    }

    @Override
    protected void load(Map<String, ?> saved) {
        SequentialLR.loadAll(schedulers, saved.get(SCHEDULERS));
    }
}
