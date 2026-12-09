package minitorch.nn;

import minitorch.Tensor;

/**
 * Attention with several heads (PyTorch: {@code torch.nn.MultiheadAttention}): the query, key and value are each
 * projected, split into {@code numHeads} heads of embedDim / numHeads numbers, each head attends on its own
 * (softmax(q k^T / sqrt(head size)) v), and the heads, joined again, go through one more projection.
 *
 * <p>The weights are PyTorch's, with PyTorch's names: {@code in_proj_weight} (3 * embedDim, embedDim) holds the
 * three projections one under the other, {@code in_proj_bias}, and the {@code out_proj} Linear layer. Their starting
 * numbers are PyTorch's: Xavier-uniform for in_proj_weight, zeros for both biases. Inputs are (length, batch,
 * embedDim) as in PyTorch, or (batch, length, embedDim) with {@code batchFirst}, or (length, embedDim) for one
 * sequence. Not here: a key or value size other than embedDim ({@code kdim}, {@code vdim}), {@code add_bias_kv},
 * {@code add_zero_attn}.
 */
public class MultiheadAttention extends Module {
    /** The result and, when asked for, the attention weights: (batch, L, S), or (batch, heads, L, S). */
    public record Output(Tensor output, Tensor weights) {
    }

    private final int embedDim;
    private final int numHeads;
    private final double dropout;
    private final boolean batchFirst;
    private final Parameter inProjWeight;
    private final Parameter inProjBias;
    private final Linear outProj;

    public MultiheadAttention(int embedDim, int numHeads) {
        this(embedDim, numHeads, 0.0, true, false);
    }

    /** In PyTorch's order: dropout (on the attention weights, in training), bias, then batchFirst. */
    public MultiheadAttention(int embedDim, int numHeads, double dropout, boolean bias, boolean batchFirst) {
        if (embedDim < 1 || numHeads < 1 || embedDim % numHeads != 0) {
            throw new IllegalArgumentException("embedDim (" + embedDim + ") must be a multiple of numHeads ("
                                               + numHeads + ")");
        }
        if (!(dropout >= 0 && dropout <= 1)) {
            throw new IllegalArgumentException("the dropout chance must be between 0 and 1, got " + dropout);
        }
        this.embedDim = embedDim;
        this.numHeads = numHeads;
        this.dropout = dropout;
        this.batchFirst = batchFirst;
        inProjWeight = registerParameter("in_proj_weight",
                                         Init.xavierUniform(new Parameter(Tensor.zeros(3 * embedDim, embedDim))));
        inProjBias = bias ? registerParameter("in_proj_bias", new Parameter(Tensor.zeros(3 * embedDim))) : null;
        outProj = registerModule("out_proj", new Linear(embedDim, embedDim, bias));
        if (bias) {
            Init.zeros(outProj.bias());
        }
    }

    /** Self-attention: the input is the query, the key and the value. */
    @Override
    public Tensor forward(Tensor x) {
        return forward(x, x, x, null, null, false, false, true).output();
    }

    /** The output only, without masks. */
    public Tensor forward(Tensor query, Tensor key, Tensor value) {
        return forward(query, key, value, null, null, false, false, true).output();
    }

    /**
     * Everything PyTorch's forward takes. {@code keyPaddingMask} (batch, S): not 0 where a key is padding and must
     * be left out (PyTorch's True). {@code attnMask}: added to the scores, (L, S) or (batch * heads, L, S); use
     * -infinity to shut a place out. {@code isCausal}: no key after the query's place (then attnMask must be null).
     * The weights come back when {@code needWeights}, averaged over the heads when {@code averageAttnWeights}.
     */
    public Output forward(Tensor query, Tensor key, Tensor value, Tensor keyPaddingMask, Tensor attnMask,
                          boolean isCausal, boolean needWeights, boolean averageAttnWeights) {
        boolean single = query.dim() == 2;
        Tensor q = batchFirstForm(query, single);
        Tensor k = batchFirstForm(key, single);
        Tensor v = batchFirstForm(value, single);
        int batch = q.size(0);
        int queries = q.size(1);
        int keys = k.size(1);
        if (k.size(0) != batch || v.size(0) != batch || v.size(1) != keys) {
            throw new IllegalArgumentException("the query, key and value do not fit together: " + query.shape()
                                               + ", " + key.shape() + ", " + value.shape());
        }
        int head = embedDim / numHeads;
        Tensor qs = heads(project(q, 0), batch, queries, head);
        Tensor ks = heads(project(k, 1), batch, keys, head);
        Tensor vs = heads(project(v, 2), batch, keys, head);
        Tensor mask = mask(keyPaddingMask, attnMask, batch, queries, keys, single);
        if (isCausal && attnMask == null) {
            mask = mask == null ? Attention.causalMask(queries, keys) : mask.add(Attention.causalMask(queries, keys));
        }
        Tensor[] weights = new Tensor[1];
        Tensor attended = Attention.attend(qs, ks, vs, mask, isTraining() ? dropout : 0.0, false, Double.NaN,
                                           weights);
        Tensor joined = attended.permute(0, 2, 1, 3).reshape(batch, queries, embedDim);
        Tensor out = outProj.forward(joined);
        out = single ? out.squeeze(0) : batchFirst ? out : out.transpose(0, 1);
        if (!needWeights) {
            return new Output(out, null);
        }
        Tensor w = averageAttnWeights ? weights[0].mean(1) : weights[0];
        return new Output(out, single ? w.squeeze(0) : w);
    }

    /** (batch, length, embedDim), whatever form the input came in. */
    private Tensor batchFirstForm(Tensor x, boolean single) {
        if (x.dim() != (single ? 2 : 3) || x.size(-1) != embedDim) {
            throw new IllegalArgumentException("MultiheadAttention(" + embedDim + ") needs (length, batch, "
                                               + embedDim + "), (batch, length, " + embedDim + ") with batchFirst, "
                                               + "or (length, " + embedDim + "); got " + x.shape());
        }
        if (single) {
            return x.unsqueeze(0);
        }
        return batchFirst ? x : x.transpose(0, 1);
    }

    /** Projection {@code part} (0: query, 1: key, 2: value) of the input. */
    private Tensor project(Tensor x, int part) {
        Tensor w = inProjWeight.slice(0, part * embedDim, (part + 1) * embedDim);
        Tensor b = inProjBias == null ? null : inProjBias.slice(0, part * embedDim, (part + 1) * embedDim);
        return Functional.linear(x, w, b);
    }

    /** (batch, length, embedDim) to (batch, heads, length, head size). */
    private Tensor heads(Tensor x, int batch, int length, int head) {
        return x.reshape(batch, length, numHeads, head).permute(0, 2, 1, 3);
    }

    /** Both masks as one added mask that broadcasts to (batch, heads, L, S), or null when there is none. */
    private Tensor mask(Tensor keyPaddingMask, Tensor attnMask, int batch, int queries, int keys, boolean single) {
        Tensor mask = null;
        if (attnMask != null) {
            if (attnMask.dim() == 2 && attnMask.size(0) == queries && attnMask.size(1) == keys) {
                mask = attnMask;
            } else if (attnMask.dim() == 3 && attnMask.size(0) == batch * numHeads && attnMask.size(1) == queries
                       && attnMask.size(2) == keys) {
                mask = attnMask.reshape(batch, numHeads, queries, keys);
            } else {
                throw new IllegalArgumentException("attnMask needs (" + queries + ", " + keys + ") or ("
                                                   + batch * numHeads + ", " + queries + ", " + keys + "); got "
                                                   + attnMask.shape());
            }
        }
        if (keyPaddingMask != null) {
            Tensor padding = single ? keyPaddingMask.unsqueeze(0) : keyPaddingMask;
            if (padding.dim() != 2 || padding.size(0) != batch || padding.size(1) != keys) {
                throw new IllegalArgumentException("keyPaddingMask needs (" + batch + ", " + keys + "); got "
                                                   + keyPaddingMask.shape());
            }
            Tensor shut = Attention.shutWhere(padding).reshape(batch, 1, 1, keys);
            mask = mask == null ? shut : mask.add(shut);
        }
        return mask;
    }

    public Parameter inProjWeight() {
        return inProjWeight;
    }

    /** The bias of the three projections, or null when the layer has none. */
    public Parameter inProjBias() {
        return inProjBias;
    }

    public Linear outProj() {
        return outProj;
    }
}
