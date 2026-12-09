package minitorch.nn;

import minitorch.Tensor;

/**
 * One block of a Transformer encoder (PyTorch: {@code torch.nn.TransformerEncoderLayer}): self-attention, then a
 * two-layer feed-forward network, each with a skip connection, dropout and a LayerNorm. After PyTorch's default
 * (normFirst false): x = norm1(x + attention(x)), then x = norm2(x + feedForward(x)). With normFirst:
 * x = x + attention(norm1(x)), then x = x + feedForward(norm2(x)).
 *
 * <p>The parts and their names are PyTorch's ({@code self_attn}, {@code linear1}, {@code linear2}, {@code norm1},
 * {@code norm2}), so a state dict from PyTorch loads as it is. Inputs are (length, batch, dModel), or
 * (batch, length, dModel) with {@code batchFirst}, or (length, dModel).
 */
public class TransformerEncoderLayer extends Module {
    private final MultiheadAttention selfAttn;
    private final Linear linear1;
    private final Dropout dropout;
    private final Linear linear2;
    private final LayerNorm norm1;
    private final LayerNorm norm2;
    private final Dropout dropout1;
    private final Dropout dropout2;
    private final boolean gelu;
    private final boolean normFirst;

    /** PyTorch's defaults: a feed-forward size of 2048, dropout 0.1, ReLU, (length, batch, dModel). */
    public TransformerEncoderLayer(int dModel, int nhead) {
        this(dModel, nhead, 2048, 0.1, "relu", 1e-5, false, false, true);
    }

    /**
     * In PyTorch's order. {@code activation}: "relu" or "gelu". {@code bias} false: no bias in the linear layers,
     * the attention and the LayerNorms.
     */
    public TransformerEncoderLayer(int dModel, int nhead, int dimFeedforward, double dropout, String activation,
                                   double layerNormEps, boolean batchFirst, boolean normFirst, boolean bias) {
        if (!activation.equals("relu") && !activation.equals("gelu")) {
            throw new IllegalArgumentException("the activation is \"relu\" or \"gelu\"; got \"" + activation + "\"");
        }
        selfAttn = registerModule("self_attn", new MultiheadAttention(dModel, nhead, dropout, bias, batchFirst));
        linear1 = registerModule("linear1", new Linear(dModel, dimFeedforward, bias));
        this.dropout = registerModule("dropout", new Dropout(dropout));
        linear2 = registerModule("linear2", new Linear(dimFeedforward, dModel, bias));
        norm1 = registerModule("norm1", new LayerNorm(new int[] {dModel}, layerNormEps, true, bias));
        norm2 = registerModule("norm2", new LayerNorm(new int[] {dModel}, layerNormEps, true, bias));
        dropout1 = registerModule("dropout1", new Dropout(dropout));
        dropout2 = registerModule("dropout2", new Dropout(dropout));
        gelu = activation.equals("gelu");
        this.normFirst = normFirst;
    }

    @Override
    public Tensor forward(Tensor src) {
        return forward(src, null, null, false);
    }

    /**
     * With masks, as {@link MultiheadAttention#forward(Tensor, Tensor, Tensor, Tensor, Tensor, boolean, boolean,
     * boolean)} takes them: {@code srcMask} added to the scores, {@code srcKeyPaddingMask} not 0 at padding,
     * {@code isCausal} for no look ahead.
     */
    public Tensor forward(Tensor src, Tensor srcMask, Tensor srcKeyPaddingMask, boolean isCausal) {
        Tensor x = src;
        if (normFirst) {
            x = x.add(attention(norm1.forward(x), srcMask, srcKeyPaddingMask, isCausal));
            return x.add(feedForward(norm2.forward(x)));
        }
        x = norm1.forward(x.add(attention(x, srcMask, srcKeyPaddingMask, isCausal)));
        return norm2.forward(x.add(feedForward(x)));
    }

    private Tensor attention(Tensor x, Tensor mask, Tensor keyPaddingMask, boolean isCausal) {
        return dropout1.forward(selfAttn.forward(x, x, x, keyPaddingMask, mask, isCausal, false, true).output());
    }

    private Tensor feedForward(Tensor x) {
        Tensor hidden = linear1.forward(x);
        hidden = gelu ? Functional.gelu(hidden) : hidden.relu();
        return dropout2.forward(linear2.forward(dropout.forward(hidden)));
    }

    public MultiheadAttention selfAttn() {
        return selfAttn;
    }
}
