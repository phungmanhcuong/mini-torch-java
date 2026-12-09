package minitorch.nn;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

import minitorch.Tensor;

/**
 * A list of weights (PyTorch: {@code torch.nn.ParameterList}). The weights are named "0", "1", "2", ..., and the
 * model knows them: they are trained, saved and loaded with it.
 */
public class ParameterList extends Module implements Iterable<Parameter> {
    private final List<Parameter> weights = new ArrayList<>();

    public ParameterList(Parameter... weights) {
        for (Parameter weight : weights) {
            append(weight);
        }
    }

    /** Adds a weight at the end, and returns this list (PyTorch: {@code append}). */
    public final ParameterList append(Parameter weight) {
        weights.add(registerParameter(String.valueOf(weights.size()), weight));
        return this;
    }

    /** The weight at this place; a negative place counts from the end, as in PyTorch. */
    public Parameter get(int index) {
        return weights.get(index < 0 ? index + weights.size() : index);
    }

    public int size() {
        return weights.size();
    }

    @Override
    public Iterator<Parameter> iterator() {
        return List.copyOf(weights).iterator();
    }

    /** Refused, as in PyTorch: a list of weights is not a layer. */
    @Override
    public Tensor forward(Tensor x) {
        throw new UnsupportedOperationException("a ParameterList has no forward(); use its weights one by one");
    }
}
