package minitorch.nn;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

import minitorch.Tensor;

/**
 * A list of parts that the model walks through itself (PyTorch: {@code torch.nn.ModuleList}). The parts are named
 * "0", "1", "2", ..., so the weight of the first one is "0.weight". Unlike a plain Java list, the model knows these
 * parts: their weights are trained, saved and loaded with it.
 *
 * <p>The list has no calculation of its own: the model that holds it decides what to do with each part.
 */
public class ModuleList extends Module implements Iterable<Module> {
    private final List<Module> parts = new ArrayList<>();

    public ModuleList(Module... parts) {
        for (Module part : parts) {
            append(part);
        }
    }

    public ModuleList(List<? extends Module> parts) {
        parts.forEach(this::append);
    }

    /** Adds a part at the end, and returns this list (PyTorch: {@code append}). */
    public final ModuleList append(Module part) {
        parts.add(registerModule(String.valueOf(parts.size()), part));
        return this;
    }

    /** The part at this place; a negative place counts from the end, as in PyTorch. */
    public Module get(int index) {
        return parts.get(index < 0 ? index + parts.size() : index);
    }

    public int size() {
        return parts.size();
    }

    @Override
    public Iterator<Module> iterator() {
        return List.copyOf(parts).iterator();
    }

    /** Refused, as in PyTorch: a list is not a layer. Call the parts one by one. */
    @Override
    public Tensor forward(Tensor x) {
        throw new UnsupportedOperationException("a ModuleList has no forward(); call its parts one by one");
    }
}
