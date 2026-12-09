package minitorch.nn;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Tensor;

/**
 * Parts under names the model chooses while it runs (PyTorch: {@code torch.nn.ModuleDict}). The part "left" has the
 * weight "left.weight". The model knows these parts: their weights are trained, saved and loaded with it. The names
 * keep the order in which they were put in.
 *
 * <p>Like {@link ModuleList}, it has no calculation of its own.
 */
public class ModuleDict extends Module {
    private final Map<String, Module> parts = new LinkedHashMap<>();

    public ModuleDict() {
        // empty: parts come with put()
    }

    public ModuleDict(Map<String, ? extends Module> parts) {
        parts.forEach(this::put);
    }

    /** Adds a part under a name, or replaces the part that had the name; returns this dictionary. */
    public final ModuleDict put(String name, Module part) {
        parts.put(name, registerModule(name, part));
        return this;
    }

    /** The part with this name, or null when there is none. */
    public Module get(String name) {
        return parts.get(name);
    }

    public boolean containsKey(String name) {
        return parts.containsKey(name);
    }

    /** The names, in the order they were put in. */
    public List<String> keys() {
        return new ArrayList<>(parts.keySet());
    }

    public int size() {
        return parts.size();
    }

    /** Refused, as in PyTorch: a dictionary is not a layer. Call the parts by name. */
    @Override
    public Tensor forward(Tensor x) {
        throw new UnsupportedOperationException("a ModuleDict has no forward(); call its parts by name");
    }
}
