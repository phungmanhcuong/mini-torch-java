package minitorch.nn;

import java.util.AbstractMap;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

import minitorch.Tensor;

/**
 * A part of a model: it holds weights (Parameters), other numbers it must remember (buffers) and smaller parts
 * (Modules), each under a name (PyTorch: {@code torch.nn.Module}).
 *
 * <p>A weight's full name joins the names on the way to it: the part {@code conv1} of a model and its {@code weight}
 * give "conv1.weight". Those are the names PyTorch uses in its weight files, so a file saved by PyTorch loads into
 * the same model written with these classes. PyTorch finds the parts by looking at an object's attributes; Java has
 * to be told, so a module registers each weight and each smaller part in its constructor:
 *
 * <pre>
 * class Net extends Module {
 *     private final Linear hidden = registerModule("hidden", new Linear(2, 8));
 *     private final Linear out = registerModule("out", new Linear(8, 1));
 *
 *     public Tensor forward(Tensor x) {
 *         return out.forward(hidden.forward(x).tanh());
 *     }
 * }
 * </pre>
 */
public abstract class Module {
    private final Map<String, Parameter> parameters = new LinkedHashMap<>();
    private final Map<String, Tensor> buffers = new LinkedHashMap<>();
    private final Map<String, Module> children = new LinkedHashMap<>();
    private boolean training = true;

    /** What the module computes from its input. PyTorch calls it through {@code module(x)}; here: module.forward(x). */
    public abstract Tensor forward(Tensor input);

    // ----- registering

    /** Registers (or replaces) a smaller part under a name, and returns it. */
    protected final <T extends Module> T registerModule(String name, T module) {
        free(name, children, module);
        if (module != null && module.modules().contains(this)) {
            throw new IllegalArgumentException("a module cannot hold itself, directly or through its parts");
        }
        children.put(checked(name), module);
        return module;
    }

    /** Registers (or replaces) a weight under a name, and returns it. */
    protected final Parameter registerParameter(String name, Parameter parameter) {
        free(name, parameters, parameter);
        parameters.put(checked(name), parameter);
        return parameter;
    }

    /**
     * Registers numbers that belong to the module and are saved with it, but are not trained: the running mean of a
     * BatchNorm layer, for example. Returns the tensor.
     */
    protected final Tensor registerBuffer(String name, Tensor buffer) {
        free(name, buffers, buffer);
        if (buffer.requiresGrad()) {
            throw new IllegalArgumentException("a buffer is not trained; " + name + " wants a gradient");
        }
        buffers.put(checked(name), buffer);
        return buffer;
    }

    /** Refuses nothing-at-all, and a name that another kind of part already has (it would hide it in the state). */
    private void free(String name, Map<String, ?> own, Object part) {
        if (part == null) {
            throw new IllegalArgumentException("there is nothing to register under \"" + name + "\"");
        }
        for (Map<String, ?> kind : List.of(parameters, buffers, children)) {
            if (kind != own && kind.containsKey(name)) {
                throw new IllegalArgumentException("the name \"" + name + "\" is already taken in this module");
            }
        }
    }

    private static String checked(String name) {
        if (name.isEmpty() || name.contains(".")) {
            throw new IllegalArgumentException("a name cannot be empty or hold a dot: \"" + name + "\"");
        }
        return name;
    }

    // ----- looking inside

    /** The smaller parts, in the order they were registered. A part under two names is listed under its first. */
    public List<Map.Entry<String, Module>> namedChildren() {
        List<Map.Entry<String, Module>> copies = new ArrayList<>();
        Set<Module> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        children.forEach((name, child) -> {
            if (seen.add(child)) {
                copies.add(Map.entry(name, child));  // copies: changing one changes nothing in the module
            }
        });
        return copies;
    }

    /** This part and every part inside it, this one first. A part registered under two names is listed once. */
    public List<Module> modules() {
        Set<Module> found = Collections.newSetFromMap(new IdentityHashMap<>());
        List<Module> inOrder = new ArrayList<>();
        modules(found, inOrder);
        return inOrder;
    }

    private void modules(Set<Module> found, List<Module> inOrder) {
        if (found.add(this)) {
            inOrder.add(this);
            for (Module child : children.values()) {
                child.modules(found, inOrder);
            }
        }
    }

    /** (full name, weight) for every weight. A weight that two parts share is listed once, under its first name. */
    public List<Map.Entry<String, Parameter>> namedParameters() {
        Set<Parameter> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        List<Map.Entry<String, Parameter>> found = new ArrayList<>();
        collect("", found, seen, Collections.newSetFromMap(new IdentityHashMap<>()));
        return found;
    }

    private void collect(String prefix, List<Map.Entry<String, Parameter>> found, Set<Parameter> seen,
                         Set<Module> visited) {
        if (!visited.add(this)) {
            return;  // a part reached a second time (under another name, or through a loop) adds nothing new
        }
        for (Map.Entry<String, Parameter> entry : parameters.entrySet()) {
            if (seen.add(entry.getValue())) {
                found.add(new AbstractMap.SimpleEntry<>(prefix + entry.getKey(), entry.getValue()));
            }
        }
        for (Map.Entry<String, Module> child : children.entrySet()) {
            child.getValue().collect(prefix + child.getKey() + ".", found, seen, visited);
        }
    }

    /** Every weight once: what an optimizer is given. */
    public List<Parameter> parameters() {
        List<Parameter> found = new ArrayList<>();
        for (Map.Entry<String, Parameter> entry : namedParameters()) {
            found.add(entry.getValue());
        }
        return found;
    }

    /**
     * {full name: tensor} for every weight and every buffer, in PyTorch's order: a part's own weights, then its own
     * buffers, then the parts inside it. A shared weight appears under each of its names. The tensors are the
     * model's own, not copies.
     */
    public Map<String, Tensor> stateDict() {
        Map<String, Tensor> state = new LinkedHashMap<>();
        state("", state);
        return state;
    }

    private void state(String prefix, Map<String, Tensor> state) {
        parameters.forEach((name, parameter) -> state.put(prefix + name, parameter));
        buffers.forEach((name, buffer) -> state.put(prefix + name, buffer));
        children.forEach((name, child) -> child.state(prefix + name + ".", state));
    }

    /** The names the model has but the given state lacks, and the names given that the model does not have. */
    public record LoadResult(List<String> missing, List<String> unexpected) {
    }

    /**
     * Copies the numbers of {@code state} into the model's own weights and buffers. Every name of the model must be
     * there and no other, and every shape must fit (PyTorch: {@code load_state_dict(state)}, which is strict).
     */
    public LoadResult loadStateDict(Map<String, Tensor> state) {
        return loadStateDict(state, true);
    }

    /**
     * The same; with {@code strict} false, names that are missing or unexpected are returned, not refused. A shape
     * that does not fit is always refused. Nothing is copied unless everything can be.
     */
    public LoadResult loadStateDict(Map<String, Tensor> state, boolean strict) {
        Map<String, Tensor> own = stateDict();
        Set<String> missing = new TreeSet<>(own.keySet());
        missing.removeAll(state.keySet());
        Set<String> unexpected = new TreeSet<>(state.keySet());
        unexpected.removeAll(own.keySet());
        if (strict && (!missing.isEmpty() || !unexpected.isEmpty())) {
            throw new IllegalArgumentException("the state does not fit the model: missing " + missing
                                               + ", unexpected " + unexpected);
        }
        for (Map.Entry<String, Tensor> entry : state.entrySet()) {
            Tensor target = own.get(entry.getKey());
            if (target != null && !target.shape().equals(entry.getValue().shape())) {
                throw new IllegalArgumentException(entry.getKey() + ": the state has shape "
                    + entry.getValue().shape() + ", the model " + target.shape());
            }
        }
        for (Map.Entry<String, Tensor> entry : state.entrySet()) {
            Tensor target = own.get(entry.getKey());
            if (target != null) {
                System.arraycopy(entry.getValue().data(), 0, target.data(), 0, target.numel());
            }
        }
        return new LoadResult(new ArrayList<>(missing), new ArrayList<>(unexpected));
    }

    // ----- switches

    /** Training mode (true) or test mode for this part and every part inside it. Returns this part. */
    public Module train(boolean on) {
        for (Module module : modules()) {
            module.training = on;
        }
        return this;
    }

    public Module train() {
        return train(true);
    }

    /** Test mode: Dropout passes everything through, BatchNorm uses its running numbers. */
    public Module eval() {
        return train(false);
    }

    public boolean isTraining() {
        return training;
    }

    /** Forgets the gradient of every weight. */
    public void zeroGrad() {
        for (Parameter parameter : parameters()) {
            parameter.zeroGrad();
        }
    }
}
