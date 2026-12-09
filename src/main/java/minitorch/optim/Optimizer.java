package minitorch.optim;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import minitorch.Tensor;
import minitorch.nn.Parameter;

/**
 * What changes the weights after {@code loss.backward()} has found their gradients
 * (PyTorch: {@code torch.optim.Optimizer}). One training step is always the same three lines:
 *
 * <pre>
 * optimizer.zeroGrad();   // forget the last step's gradients
 * loss.backward();        // find this step's gradients
 * optimizer.step();       // move every weight a little, against its gradient
 * </pre>
 *
 * A weight without a gradient (it took no part in the loss) is left alone by {@code step()}, as in PyTorch. A list
 * that holds the same weight twice is refused (PyTorch only warns, and then moves that weight twice per step):
 * {@code model.parameters()} gives each weight once.
 *
 * <p>The weights are kept in groups ({@link ParamGroup}), each with its own settings; most optimizers have one
 * group. What an optimizer remembers between steps (running averages, step counts) can be taken out with
 * {@link #stateDict()} and put back with {@link #loadStateDict}, to stop a training run and go on later.
 */
public abstract class Optimizer {
    /** The switch that turns the step around, to make the result bigger, not smaller (PyTorch: maximize). */
    public static final String MAXIMIZE = "maximize";
    static final String STEP = "step";
    private static final String STATE = "state";
    private static final String PARAM_GROUPS = "param_groups";
    private static final String PARAMS = "params";

    /** Every weight, of all groups, in order. */
    protected final List<Parameter> parameters;
    /** The learning rate of the first group. Change it with {@link #setLr}, not here. */
    protected double lr;
    private final List<Parameter> all = new ArrayList<>();
    private final List<ParamGroup> groups = new ArrayList<>();
    private final Map<String, Object> defaults = new LinkedHashMap<>();
    private final Map<Parameter, Map<String, Object>> states = new IdentityHashMap<>();

    /** What one weight's step does: {@code w} are the weight's numbers, {@code g} its gradient's. */
    @FunctionalInterface
    protected interface Update {
        void apply(ParamGroup group, float[] w, float[] g, Map<String, Object> state);
    }

    protected Optimizer(List<Parameter> parameters, double lr) {
        this(parameters, lr, Map.of());
    }

    /**
     * @param defaults the optimizer's other settings by PyTorch's names, each a Double or a Boolean: what a group
     *                 gets when it does not say otherwise
     */
    protected Optimizer(List<Parameter> parameters, double lr, Map<String, ?> defaults) {
        if (parameters.isEmpty()) {
            throw new IllegalArgumentException("an optimizer needs at least one weight");
        }
        if (!(lr >= 0)) {
            throw new IllegalArgumentException("the learning rate cannot be negative: " + lr);
        }
        this.parameters = Collections.unmodifiableList(all);
        this.defaults.put(ParamGroup.LR, lr);
        this.defaults.putAll(defaults);
        this.defaults.putIfAbsent(MAXIMIZE, Boolean.FALSE);
        this.lr = lr;
        add(parameters, Map.of());
    }

    /** Moves every weight once, using its gradient. */
    public abstract void step();

    /** Forgets every weight's gradient; without it, the next backward() would add to the old gradients. */
    public void zeroGrad() {
        zeroGrad(true);
    }

    /**
     * As {@link #zeroGrad()}; with {@code setToNone} false, a gradient that is there is filled with zeros and kept
     * (PyTorch: {@code zero_grad(set_to_none=False)}). A weight with a gradient of zeros still takes its step, which
     * matters with momentum or weight decay; a weight with no gradient is left alone.
     */
    public void zeroGrad(boolean setToNone) {
        for (Parameter parameter : all) {
            Tensor grad = parameter.grad();
            if (setToNone || grad == null) {
                parameter.zeroGrad();
            } else {
                Arrays.fill(grad.data(), 0f);
            }
        }
    }

    /** The learning rate: how big a step is. With several groups: the first group's. */
    public double lr() {
        return lr;
    }

    /** Sets the learning rate of every group. */
    public void setLr(double lr) {
        if (!(lr >= 0)) {
            throw new IllegalArgumentException("the learning rate cannot be negative: " + lr);
        }
        for (ParamGroup group : groups) {
            group.setLr(lr);
        }
    }

    /** The groups of weights with their settings (PyTorch: {@code optimizer.param_groups}). */
    public List<ParamGroup> paramGroups() {
        return Collections.unmodifiableList(groups);
    }

    /** More weights, with the settings the optimizer was made with (PyTorch: {@code add_param_group}). */
    public ParamGroup addParamGroup(List<Parameter> parameters) {
        return add(parameters, Map.of());
    }

    /**
     * More weights with some settings of their own, by PyTorch's names, such as {@code Map.of("lr", 0.1)}; the
     * settings not named are the ones the optimizer was made with.
     */
    public ParamGroup addParamGroup(List<Parameter> parameters, Map<String, ?> options) {
        return add(parameters, options);
    }

    private ParamGroup add(List<Parameter> more, Map<String, ?> options) {
        Set<Parameter> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        seen.addAll(all);
        for (Parameter parameter : more) {
            if (!seen.add(parameter)) {
                throw new IllegalArgumentException("the same weight is in the list twice");
            }
        }
        for (String name : options.keySet()) {
            if (!defaults.containsKey(name)) {
                throw new IllegalArgumentException("this optimizer has no setting named " + name + "; it has "
                                                   + defaults.keySet());
            }
        }
        ParamGroup group = new ParamGroup(this, more);
        groups.add(group);
        defaults.forEach(group::put);
        options.forEach(group::put);
        all.addAll(group.parameters());
        return group;
    }

    /** Keeps {@link #lr} the first group's rate. */
    void rateChanged(ParamGroup group, double rate) {
        if (groups.get(0) == group) {
            lr = rate;
        }
    }

    /**
     * Runs {@code update} for every weight that has a gradient, group by group. With the group's switch
     * {@code "maximize"} on, the update gets the gradient with its sign turned.
     */
    protected final void eachWithGradient(Update update) {
        for (ParamGroup group : groups) {
            boolean maximize = group.flag(MAXIMIZE);
            for (Parameter parameter : group.parameters()) {
                Tensor grad = parameter.grad();
                if (grad != null) {
                    float[] g = maximize ? negated(grad.data()) : grad.data();
                    update.apply(group, parameter.data(), g, states.computeIfAbsent(parameter, p -> new LinkedHashMap<>()));
                }
            }
        }
    }

    private static float[] negated(float[] values) {
        float[] turned = new float[values.length];
        for (int i = 0; i < values.length; i++) {
            turned[i] = -values[i];
        }
        return turned;
    }

    /** One of a weight's remembered arrays, by PyTorch's name; made of zeros when it is not there yet. */
    protected static float[] buffer(Map<String, Object> state, String name, int length) {
        return (float[]) state.computeIfAbsent(name, n -> new float[length]);
    }

    /** Counts this step of a weight and returns its number, from 1 (PyTorch: {@code state["step"]}). */
    protected static long count(Map<String, Object> state) {
        long step = ((Number) state.getOrDefault(STEP, 0L)).longValue() + 1;
        state.put(STEP, step);
        return step;
    }

    /**
     * Everything the optimizer remembers, as plain values (PyTorch: {@code optimizer.state_dict()}):
     *
     * <pre>
     * "state":        a list with one map per weight, in order: its remembered arrays as tensors under PyTorch's
     *                 names ("momentum_buffer", "exp_avg", ...) and its counters as numbers ("step"); an empty map
     *                 for a weight that has not taken a step
     * "param_groups": a list with one map per group: its settings, and under "params" the positions of its weights
     * </pre>
     *
     * The weights themselves are not in it: they are the model's {@code stateDict()}. The tensors are copies.
     */
    public Map<String, Object> stateDict() {
        List<Object> state = new ArrayList<>();
        for (Parameter parameter : all) {
            Map<String, Object> copy = new LinkedHashMap<>();
            states.getOrDefault(parameter, Map.of()).forEach((name, value) ->
                copy.put(name, value instanceof float[] numbers ? new Tensor(numbers.clone(), parameter.shape()) : value));
            state.add(copy);
        }
        List<Object> packed = new ArrayList<>();
        long position = 0;
        for (ParamGroup group : groups) {
            Map<String, Object> one = group.options();
            List<Object> positions = new ArrayList<>();
            for (int i = 0; i < group.parameters().size(); i++) {
                positions.add(position++);
            }
            one.put(PARAMS, positions);
            packed.add(one);
        }
        Map<String, Object> saved = new LinkedHashMap<>();
        saved.put(STATE, state);
        saved.put(PARAM_GROUPS, packed);
        return saved;
    }

    /**
     * Puts back what {@link #stateDict()} gave (PyTorch: {@code load_state_dict}). The optimizer must have been made
     * with the same groups of the same weights; the saved settings replace the current ones, as in PyTorch. Make a
     * learning-rate schedule before calling this, or the schedule's first step overwrites the loaded rates.
     */
    public void loadStateDict(Map<String, ?> saved) {
        try {
            List<?> savedGroups = (List<?>) saved.get(PARAM_GROUPS);
            List<?> savedStates = (List<?>) saved.get(STATE);
            if (savedGroups.size() != groups.size() || savedStates.size() != all.size()) {
                throw new IllegalArgumentException("the saved state has " + savedGroups.size() + " groups and "
                                                   + savedStates.size() + " weights; this optimizer has "
                                                   + groups.size() + " and " + all.size());
            }
            for (int g = 0; g < groups.size(); g++) {
                loadGroup(groups.get(g), (Map<?, ?>) savedGroups.get(g));
            }
            for (int p = 0; p < all.size(); p++) {
                loadState(all.get(p), (Map<?, ?>) savedStates.get(p));
            }
        } catch (ClassCastException | NullPointerException e) {
            throw new IllegalArgumentException("this is not an optimizer's saved state", e);
        }
    }

    private static void loadGroup(ParamGroup group, Map<?, ?> saved) {
        int count = ((List<?>) saved.get(PARAMS)).size();
        if (count != group.parameters().size()) {
            throw new IllegalArgumentException("a saved group has " + count + " weights, the optimizer's has "
                                               + group.parameters().size());
        }
        saved.forEach((name, value) -> {
            if (!name.equals(PARAMS)) {
                group.put((String) name, value);
            }
        });
    }

    private void loadState(Parameter parameter, Map<?, ?> saved) {
        Map<String, Object> state = new LinkedHashMap<>();
        saved.forEach((name, value) -> {
            if (value instanceof Tensor tensor) {
                if (tensor.numel() != parameter.numel()) {
                    throw new IllegalArgumentException("the saved " + name + " has shape " + tensor.shape()
                                                       + ", its weight " + parameter.shape());
                }
                state.put((String) name, tensor.data().clone());
            } else {
                state.put((String) name, value);
            }
        });
        if (state.isEmpty()) {
            states.remove(parameter);
        } else {
            states.put(parameter, state);
        }
    }
}
