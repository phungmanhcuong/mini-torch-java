package minitorch.nn;

import minitorch.Tensor;

/** Scaled dot-product attention; {@link Functional} and {@link MultiheadAttention} are the public entry points. */
final class Attention {
    private Attention() {
    }

    /**
     * softmax(q k^T * scale + mask) v over the last two axes: q (..., L, E), k (..., S, E), v (..., S, Ev). The mask
     * is added to the scores (-infinity shuts a place out) and broadcast to (..., L, S); causal shuts out every key
     * after the query's own place, counted from the top left, as in PyTorch. A NaN scale means 1 / sqrt(E).
     * {@code weights}, when not null, receives the attention weights (after dropout) at index 0.
     */
    static Tensor attend(Tensor q, Tensor k, Tensor v, Tensor mask, double dropoutP, boolean causal, double scale,
                         Tensor[] weights) {
        if (q.dim() < 2 || k.dim() < 2 || v.dim() < 2 || q.size(-1) != k.size(-1) || k.size(-2) != v.size(-2)) {
            throw new IllegalArgumentException("attention needs q (..., L, E), k (..., S, E) and v (..., S, Ev); got "
                                               + q.shape() + ", " + k.shape() + " and " + v.shape());
        }
        if (causal && mask != null) {
            throw new IllegalArgumentException("give either a mask or causal, not both, as in PyTorch");
        }
        double factor = Double.isNaN(scale) ? 1.0 / Math.sqrt(q.size(-1)) : scale;
        Tensor scores = q.matmul(k.transpose(-2, -1)).mul(factor);
        if (causal) {
            scores = scores.add(causalMask(q.size(-2), k.size(-2)));
        } else if (mask != null) {
            scores = scores.add(mask);
        }
        Tensor attention = scores.softmax(-1);
        if (dropoutP > 0) {
            attention = Functional.dropout(attention, dropoutP, true);
        }
        if (weights != null) {
            weights[0] = attention;
        }
        return attention.matmul(v);
    }

    /** (L, S): 0 where key s may be seen from query l (s <= l), -infinity after. */
    static Tensor causalMask(int queries, int keys) {
        float[] mask = new float[queries * keys];
        for (int l = 0; l < queries; l++) {
            for (int s = l + 1; s < keys; s++) {
                mask[l * keys + s] = Float.NEGATIVE_INFINITY;
            }
        }
        return new Tensor(mask, queries, keys);
    }

    /** A mask of yes and no as an added mask: -infinity where {@code shut} is not 0, else 0. */
    static Tensor shutWhere(Tensor shut) {
        float[] in = shut.data();
        float[] mask = new float[in.length];
        for (int i = 0; i < in.length; i++) {
            mask[i] = in[i] != 0f ? Float.NEGATIVE_INFINITY : 0f;
        }
        return new Tensor(mask, shut.shape());
    }
}
