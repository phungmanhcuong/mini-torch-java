package minitorch.nn;

import java.util.ArrayList;
import java.util.List;

import minitorch.Tensor;

/**
 * Layers in a row: the output of each one is the input of the next (PyTorch: {@code torch.nn.Sequential}). The
 * layers are named "0", "1", "2", ..., so the first layer's weight is "0.weight", as in PyTorch.
 */
public class Sequential extends Module {
    private final List<Module> layers = new ArrayList<>();

    public Sequential(Module... layers) {
        for (Module layer : layers) {
            append(layer);
        }
    }

    /** Adds a layer at the end, and returns this row of layers (PyTorch: {@code append}). */
    public final Sequential append(Module layer) {
        layers.add(registerModule(String.valueOf(layers.size()), layer));
        return this;
    }

    @Override
    public Tensor forward(Tensor x) {
        Tensor out = x;
        for (Module layer : layers) {
            out = layer.forward(out);
        }
        return out;
    }

    public Module get(int index) {
        return layers.get(index);
    }

    public int size() {
        return layers.size();
    }
}
