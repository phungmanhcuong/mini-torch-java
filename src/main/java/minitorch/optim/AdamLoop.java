package minitorch.optim;

import minitorch.Rows;

/**
 * The inner loop of {@link Adam} and {@link AdamW}, in 32-bit floats (as PyTorch does for float32 weights). For each
 * weight i from start to end:
 *
 * <pre>
 * slope = g + decay * w                     (Adam's weight decay; decay is 0 for AdamW)
 * m     = beta1 * m + rest1 * slope
 * v     = beta2 * v + rest2 * slope * slope
 * w     = w * keep - size * m / (sqrt(v) + eps)   (keep is 1 - lr * decay for AdamW, else 1)
 * </pre>
 *
 * The two bias corrections are folded into size and eps once per step: lr / c1 * m / (sqrt(v) / sqrt(c2) + eps)
 * equals (lr * sqrt(c2) / c1) * m / (sqrt(v) + eps * sqrt(c2)). With Java's vector module the loop runs in
 * {@link VectorAdamLoop}, several weights per instruction; the two give the same numbers.
 *
 * @param decay Adam's weight decay, added to the gradient (0: none, skipped as in PyTorch)
 * @param keep  what the weight is multiplied by first (AdamW's decay; 1: none)
 */
record AdamLoop(float decay, float keep, float beta1, float rest1, float beta2, float rest2, float size, float eps) {

    void run(float[] w, float[] g, float[] m, float[] v, int start, int end) {
        if (Rows.vectors()) {
            VectorAdamLoop.run(this, w, g, m, v, start, end);
        } else {
            plain(w, g, m, v, start, end);
        }
    }

    /** The loop one weight at a time (also the end of the vector loop). */
    void plain(float[] w, float[] g, float[] m, float[] v, int start, int end) {
        for (int i = start; i < end; i++) {
            float slope = decay == 0f ? g[i] : g[i] + decay * w[i];
            float mean = beta1 * m[i] + rest1 * slope;
            float square = beta2 * v[i] + rest2 * slope * slope;
            m[i] = mean;
            v[i] = square;
            w[i] = w[i] * keep - size * mean / ((float) Math.sqrt(square) + eps);
        }
    }

    /**
     * The amsgrad form: the step divides by the square root of the biggest v this weight has had ({@code max}), not
     * of its v now. The same folding of the bias corrections holds.
     */
    void withBiggest(float[] w, float[] g, float[] m, float[] v, float[] max, int start, int end) {
        for (int i = start; i < end; i++) {
            float slope = decay == 0f ? g[i] : g[i] + decay * w[i];
            float mean = beta1 * m[i] + rest1 * slope;
            float square = beta2 * v[i] + rest2 * slope * slope;
            m[i] = mean;
            v[i] = square;
            max[i] = Math.max(max[i], square);
            w[i] = w[i] * keep - size * mean / ((float) Math.sqrt(max[i]) + eps);
        }
    }
}
