package minitorch.nn;

import minitorch.Tensor;

/**
 * x times the share of the standard bell curve below x: like relu, but smooth (PyTorch: {@code torch.nn.GELU}).
 * {@code new GELU("tanh")} is the older shortcut formula that GPT-2 was trained with. A layer, so that it fits in a
 * {@link Sequential}.
 */
public class GELU extends Module {
    private final String approximate;

    /** The exact form. */
    public GELU() {
        this("none");
    }

    /** "none" for the exact form, "tanh" for the shortcut (PyTorch: {@code approximate}). */
    public GELU(String approximate) {
        Functional.gelu(Tensor.zeros(1), approximate);  // refuses a form that does not exist
        this.approximate = approximate;
    }

    @Override
    public Tensor forward(Tensor x) {
        return Functional.gelu(x, approximate);
    }
}
