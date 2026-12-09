package minitorch;

/**
 * Numbers placed into a copy of a tensor at a part of it: what Python's assignment {@code x[a:b] = v} does,
 * written as PyTorch's functions {@code torch.slice_scatter}, {@code select_scatter}, {@code index_fill},
 * {@code index_copy} and {@code index_add}. The places are found by running the ordinary picking operation (slice,
 * select, indexSelect) on a tensor that holds each number's own place.
 *
 * <p>The gradient of x is 0 where a number was replaced (not where one was added); the placed numbers get the
 * gradient of the place they went to.
 */
final class Placing {
    private Placing() {
    }

    /** A tensor of x's shape whose numbers are their own places, row after row (INT64). */
    private static Tensor places(Tensor x) {
        return Creation.arange(0, x.numel(), 1, DType.INT64).reshape(x.shape());
    }

    /** src's numbers (row after row) placed at the places {@code to} of a copy of x, or added there. */
    static Tensor place(Tensor x, Tensor at, Tensor src, boolean add, String name) {
        if (src.dtype() != x.dtype()) {
            throw new IllegalArgumentException(name + " needs a source of the same kind, as in PyTorch: " + x.dtype()
                                               + " and " + src.dtype());
        }
        Tensor source = src.shape().equals(at.shape()) ? src : src.expand(at.shape().sizesForReading().clone());
        int[] to = at.toIntArray();
        double[] y = Wide.of(x).clone();
        double[] values = Wide.of(source);
        boolean[] replaced = new boolean[y.length];
        for (int k = 0; k < to.length; k++) {
            y[to[k]] = add ? y[to[k]] + values[k] : values[k];
            replaced[to[k]] = !add;
        }
        return Tensor.result(y, x.dtype(), x.shape(), new Tensor[] {x, source}, g -> {
            double[] gx = g.clone();
            for (int i = 0; i < gx.length; i++) {
                gx[i] = replaced[i] ? 0.0 : gx[i];
            }
            double[] gs = new double[to.length];
            for (int k = 0; k < to.length; k++) {
                gs[k] = g[to[k]];
            }
            return new double[][] {gx, gs};
        });
    }

    /** A copy of x with src in the part {@code x[start:end:step]} of an axis (PyTorch: {@code torch.slice_scatter}). */
    static Tensor sliceScatter(Tensor x, Tensor src, int dim, int start, int end, int step) {
        return place(x, places(x).slice(dim, start, end, step), src, false, "sliceScatter");
    }

    /** A copy of x with src at place {@code index} of an axis (PyTorch: {@code torch.select_scatter}). */
    static Tensor selectScatter(Tensor x, Tensor src, int dim, int index) {
        return place(x, places(x).select(dim, index), src, false, "selectScatter");
    }

    /** A copy of x with the rows {@code index} of an axis replaced by source's (PyTorch: {@code x.index_copy}). */
    static Tensor indexCopy(Tensor x, int dim, Tensor index, Tensor source, boolean add) {
        return place(x, places(x).indexSelect(dim, index), source, add, add ? "indexAdd" : "indexCopy");
    }

    /** A copy of x with every number of the rows {@code index} of an axis set to value (PyTorch: index_fill). */
    static Tensor indexFill(Tensor x, int dim, Tensor index, double value) {
        Tensor at = places(x).indexSelect(dim, index);
        return place(x, at, Creation.full(at.shape(), value, x.dtype()), false, "indexFill");
    }
}
