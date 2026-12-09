package minitorch.optim;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.nn.Parameter;

/**
 * Some of an optimizer's weights with their own settings (PyTorch: one entry of {@code optimizer.param_groups}).
 * Most optimizers have one group. A second group gives some weights another learning rate or weight decay:
 *
 * <pre>
 * Optimizer optimizer = new SGD(body.parameters(), 0.01, 0.9);
 * optimizer.addParamGroup(head.parameters(), Map.of("lr", 0.1));   // the rest as in the first group's defaults
 * optimizer.paramGroups().get(0).setLr(0.001);                      // PyTorch: param_groups[0]["lr"] = 0.001
 * </pre>
 *
 * A setting is a number or a switch, under PyTorch's name: {@code "lr"}, {@code "momentum"},
 * {@code "weight_decay"}, {@code "nesterov"}. One difference: PyTorch's pair {@code betas} is two numbers here,
 * {@code "beta1"} and {@code "beta2"}. The optimizer reads the settings at every step, so a change counts from the
 * next step on.
 */
public final class ParamGroup {
    /** The name of the learning rate among the settings. */
    public static final String LR = "lr";

    private final Optimizer owner;
    private final List<Parameter> parameters;
    private final Map<String, Object> options = new LinkedHashMap<>();

    ParamGroup(Optimizer owner, List<Parameter> parameters) {
        this.owner = owner;
        this.parameters = List.copyOf(parameters);
    }

    /** The weights of this group. */
    public List<Parameter> parameters() {
        return parameters;
    }

    /** This group's learning rate. */
    public double lr() {
        return get(LR);
    }

    public void setLr(double lr) {
        set(LR, lr);
    }

    /** Whether there is a setting of this name. */
    public boolean has(String name) {
        return options.containsKey(name);
    }

    /** A setting that is a number. */
    public double get(String name) {
        if (!(options.get(name) instanceof Double number)) {
            throw new IllegalArgumentException("this group has no number named " + name + "; it has " + options);
        }
        return number;
    }

    /** A setting that is a switch, such as {@code "nesterov"}. */
    public boolean flag(String name) {
        if (!(options.get(name) instanceof Boolean on)) {
            throw new IllegalArgumentException("this group has no switch named " + name + "; it has " + options);
        }
        return on;
    }

    /** Changes a number, or adds one (a learning-rate schedule keeps its starting rate here as "initial_lr"). */
    public void set(String name, double value) {
        if (name.equals(LR)) {
            if (!(value >= 0)) {
                throw new IllegalArgumentException("the learning rate cannot be negative: " + value);
            }
            owner.rateChanged(this, value);
        }
        options.put(name, value);
    }

    /** Changes a switch, or adds one. */
    public void set(String name, boolean on) {
        options.put(name, on);
    }

    /** A copy of all the settings, by name: each a Double or a Boolean. */
    public Map<String, Object> options() {
        return new LinkedHashMap<>(options);
    }

    /** Takes a setting as it comes from a map or a file: a number of any kind, or a switch. */
    void put(String name, Object value) {
        if (value instanceof Boolean on) {
            set(name, on.booleanValue());
        } else if (value instanceof Number number) {
            set(name, number.doubleValue());
        } else {
            throw new IllegalArgumentException("the setting " + name + " must be a number or true/false, got " + value);
        }
    }
}
