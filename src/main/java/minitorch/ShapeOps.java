package minitorch;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Moving, repeating, picking and placing numbers (PyTorch: {@code expand}, {@code split}, {@code gather},
 * {@code scatter}, {@code roll}, {@code flip}, {@code tril} and the like). Most of them only say, for each number of
 * the result, which number of the input it is ({@link Wide#pick}): the kind stays, a FLOAT32 tensor stays in 32 bits,
 * and the gradient goes back the same way.
 *
 * <p>What differs from PyTorch: the results are copies, not views that share the numbers of their input.
 */
final class ShapeOps {
    private ShapeOps() {
    }

    /** The steps (in numbers) to move one place along each axis, row after row. */
    static int[] strides(int[] sizes) {
        int[] strides = new int[sizes.length];
        int step = 1;
        for (int d = sizes.length - 1; d >= 0; d--) {
            strides[d] = step;
            step *= sizes[d];
        }
        return strides;
    }

    /** Where a number of a tensor of {@code sizes} comes from, given the place of each of its axes. */
    interface Source {
        int at(int[] place);
    }

    /** For each number of a tensor of {@code out}, row after row: {@code source} of its place. */
    static int[] map(Shape out, Source source) {
        int[] sizes = out.sizesForReading();
        int[] from = new int[out.count()];
        int[] place = new int[sizes.length];
        for (int i = 0; i < from.length; i++) {
            from[i] = source.at(place);
            for (int d = sizes.length - 1; d >= 0; d--) {  // the next place: the last axis moves fastest
                if (++place[d] < sizes[d]) {
                    break;
                }
                place[d] = 0;
            }
        }
        return from;
    }

    private static int offset(int[] place, int[] strides) {
        int at = 0;
        for (int d = 0; d < place.length; d++) {
            at += place[d] * strides[d];
        }
        return at;
    }

    private static int[] sizes(Tensor x) {
        return x.shape().sizesForReading();
    }

    /** An axis counted from the end when negative, checked against a rank. */
    static int axis(int dim, int rank) {
        int at = dim < 0 ? dim + rank : dim;
        if (at < 0 || at >= rank) {
            throw new IndexOutOfBoundsException("no axis " + dim + " in " + rank + " axes");
        }
        return at;
    }

    // ----- repeating

    /**
     * The numbers repeated to fill {@code sizes}: an axis of size 1 can grow, axes can be added in front, and -1
     * keeps an axis as it is (PyTorch: {@code x.expand(sizes)}).
     */
    static Tensor expand(Tensor x, int... sizes) {
        int[] own = sizes(x);
        if (sizes.length < own.length) {
            throw new IllegalArgumentException("expand to " + Arrays.toString(sizes) + ": fewer axes than " + x.shape());
        }
        int[] out = sizes.clone();
        int lead = sizes.length - own.length;
        for (int d = 0; d < out.length; d++) {
            if (out[d] == -1) {
                if (d < lead) {
                    throw new IllegalArgumentException("expand: -1 is not allowed for a new axis in front");
                }
                out[d] = own[d - lead];
            }
            if (d >= lead && own[d - lead] != 1 && own[d - lead] != out[d]) {
                throw new IllegalArgumentException("expand: the axis of size " + own[d - lead] + " cannot become "
                                                   + out[d] + "; only an axis of size 1 can grow");
            }
        }
        Shape shape = Shape.of(out);
        return Wide.pick(x, shape, Broadcast.sources(x.shape(), shape));
    }

    /** The whole tensor repeated: {@code sizes[d]} times along axis d (PyTorch: {@code x.repeat(sizes)}). */
    static Tensor repeat(Tensor x, int... times) {
        int[] own = sizes(x);
        if (times.length < own.length) {
            throw new IllegalArgumentException("repeat needs at least as many numbers as axes (" + own.length + ")");
        }
        int lead = times.length - own.length;
        int[] padded = new int[times.length];
        int[] out = new int[times.length];
        for (int d = 0; d < times.length; d++) {
            padded[d] = d < lead ? 1 : own[d - lead];
            if (times[d] < 0) {
                throw new IllegalArgumentException("repeat: a negative count " + times[d]);
            }
            out[d] = padded[d] * times[d];
        }
        int[] strides = strides(padded);
        return Wide.pick(x, Shape.of(out), map(Shape.of(out), place -> {
            int at = 0;
            for (int d = 0; d < place.length; d++) {
                at += place[d] % padded[d] * strides[d];
            }
            return at;
        }));
    }

    /** {@link #repeat}, with fewer numbers than axes taken as 1 for the axes in front (PyTorch: {@code torch.tile}). */
    static Tensor tile(Tensor x, int... times) {
        int rank = x.dim();
        if (times.length >= rank) {
            return repeat(x, times);
        }
        int[] all = new int[rank];
        Arrays.fill(all, 1);
        System.arraycopy(times, 0, all, rank - times.length, times.length);
        return repeat(x, all);
    }

    /** Each number repeated {@code times} times in a row along an axis (PyTorch: {@code x.repeat_interleave}). */
    static Tensor repeatInterleave(Tensor x, int times, int dim) {
        if (times < 0) {
            throw new IllegalArgumentException("repeatInterleave: a negative count " + times);
        }
        int[] own = sizes(x);
        int at = axis(dim, own.length);
        int[] out = own.clone();
        out[at] *= times;
        int[] strides = strides(own);
        return Wide.pick(x, Shape.of(out), map(Shape.of(out), place -> {
            int k = place[at];
            place[at] = k / times;
            int from = offset(place, strides);
            place[at] = k;
            return from;
        }));
    }

    // ----- moving

    /** The numbers turned around along the given axes (PyTorch: {@code torch.flip(x, dims)}). */
    static Tensor flip(Tensor x, int... dims) {
        int[] own = sizes(x);
        boolean[] flipped = new boolean[own.length];
        for (int dim : dims) {
            int at = axis(dim, own.length);
            if (flipped[at]) {
                throw new IllegalArgumentException("flip: axis " + dim + " is named twice");
            }
            flipped[at] = true;
        }
        int[] strides = strides(own);
        return Wide.pick(x, x.shape(), map(x.shape(), place -> {
            int at = 0;
            for (int d = 0; d < place.length; d++) {
                at += (flipped[d] ? own[d] - 1 - place[d] : place[d]) * strides[d];
            }
            return at;
        }));
    }

    /**
     * The numbers shifted along axes, those that fall off the end coming back at the start (PyTorch:
     * {@code torch.roll(x, shifts, dims)}). With no axes, the tensor is rolled as one row and keeps its shape.
     */
    static Tensor roll(Tensor x, int[] shifts, int[] dims) {
        if (dims.length == 0) {
            if (shifts.length != 1) {
                throw new IllegalArgumentException("roll without axes takes one shift");
            }
            return roll(x.reshape(-1), shifts, new int[] {0}).reshape(x.shape());
        }
        if (shifts.length != dims.length) {
            throw new IllegalArgumentException("roll: " + shifts.length + " shifts for " + dims.length + " axes");
        }
        int[] own = sizes(x);
        int[] by = new int[own.length];
        for (int k = 0; k < dims.length; k++) {
            int at = axis(dims[k], own.length);
            by[at] += shifts[k];
        }
        int[] strides = strides(own);
        return Wide.pick(x, x.shape(), map(x.shape(), place -> {
            int at = 0;
            for (int d = 0; d < place.length; d++) {
                at += Math.floorMod(place[d] - by[d], own[d]) * strides[d];
            }
            return at;
        }));
    }

    /** Axis {@code source} moved to place {@code destination}, the others keeping their order. */
    static Tensor movedim(Tensor x, int source, int destination) {
        int rank = x.dim();
        int from = axis(source, rank);
        int to = axis(destination, rank);
        List<Integer> order = new ArrayList<>();
        for (int d = 0; d < rank; d++) {
            if (d != from) {
                order.add(d);
            }
        }
        order.add(to, from);
        return x.permute(order.stream().mapToInt(Integer::intValue).toArray());
    }

    // ----- parts

    /**
     * Every {@code step}-th number along an axis from {@code start} up to (not including) {@code end}, as Python's
     * {@code x[start:end:step]}: a negative place counts from the end, and places beyond the ends are moved to them.
     */
    static Tensor slice(Tensor x, int dim, int start, int end, int step) {
        if (step <= 0) {
            throw new IllegalArgumentException("slice step must be positive, as in PyTorch; it is " + step);
        }
        int[] own = sizes(x);
        int at = axis(dim, own.length);
        int n = own[at];
        int first = Math.min(Math.max(start < 0 ? start + n : start, 0), n);
        int stop = Math.min(Math.max(end < 0 ? end + n : end, 0), n);
        int count = stop > first ? (stop - first + step - 1) / step : 0;
        int[] out = own.clone();
        out[at] = count;
        int[] strides = strides(own);
        return Wide.pick(x, Shape.of(out), map(Shape.of(out), place -> {
            int k = place[at];
            place[at] = first + k * step;
            int from = offset(place, strides);
            place[at] = k;
            return from;
        }));
    }

    /** {@code length} numbers from {@code start} along an axis; a negative start counts from the end. */
    static Tensor narrow(Tensor x, int dim, int start, int length) {
        int at = axis(dim, x.dim());
        int n = x.size(at);
        int first = start < 0 ? start + n : start;
        if (first < 0 || length < 0 || first + length > n) {
            throw new IndexOutOfBoundsException("narrow " + start + " + " + length + " of an axis of size " + n);
        }
        return x.slice(at, first, first + length);
    }

    /** One place along an axis; the axis goes (PyTorch: {@code x[i]}, {@code x.select(dim, i)}). */
    static Tensor select(Tensor x, int dim, int index) {
        int[] own = sizes(x);
        int at = axis(dim, own.length);
        int i = index < 0 ? index + own[at] : index;
        if (i < 0 || i >= own[at]) {
            throw new IndexOutOfBoundsException("index " + index + " in an axis of size " + own[at]);
        }
        int[] out = new int[own.length - 1];
        for (int d = 0, o = 0; d < own.length; d++) {
            if (d != at) {
                out[o++] = own[d];
            }
        }
        int[] strides = strides(own);
        int[] full = new int[own.length];
        return Wide.pick(x, Shape.of(out), map(Shape.of(out), place -> {
            for (int d = 0, o = 0; d < full.length; d++) {
                full[d] = d == at ? i : place[o++];
            }
            return offset(full, strides);
        }));
    }

    /** Parts of {@code size} along an axis; the last one may be smaller (PyTorch: {@code x.split(size, dim)}). */
    static List<Tensor> split(Tensor x, int size, int dim) {
        if (size <= 0) {
            throw new IllegalArgumentException("split size must be positive; it is " + size);
        }
        int at = axis(dim, x.dim());
        int n = x.size(at);
        List<Tensor> parts = new ArrayList<>();
        for (int start = 0; start < n || (n == 0 && parts.isEmpty()); start += size) {
            parts.add(x.slice(at, start, Math.min(start + size, n)));
        }
        return parts;
    }

    /** Parts of the given sizes along an axis; they must add up to its size (PyTorch: {@code x.split([..], dim)}). */
    static List<Tensor> split(Tensor x, int[] sizes, int dim) {
        int at = axis(dim, x.dim());
        int total = 0;
        for (int size : sizes) {
            if (size < 0) {
                throw new IllegalArgumentException("split: a negative size " + size);
            }
            total += size;
        }
        if (total != x.size(at)) {
            throw new IllegalArgumentException("split sizes " + Arrays.toString(sizes) + " add up to " + total
                                               + ", not to the axis size " + x.size(at));
        }
        List<Tensor> parts = new ArrayList<>();
        int start = 0;
        for (int size : sizes) {
            parts.add(x.slice(at, start, start + size));
            start += size;
        }
        return parts;
    }

    /** At most {@code chunks} parts of equal size along an axis, as PyTorch cuts them (PyTorch: {@code x.chunk}). */
    static List<Tensor> chunk(Tensor x, int chunks, int dim) {
        if (chunks <= 0) {
            throw new IllegalArgumentException("chunk needs a positive number of parts; it is " + chunks);
        }
        int n = x.size(axis(dim, x.dim()));
        return split(x, Math.max(1, (n + chunks - 1) / chunks), dim);
    }

    /** Every place along an axis, each without that axis (PyTorch: {@code x.unbind(dim)}). */
    static List<Tensor> unbind(Tensor x, int dim) {
        int at = axis(dim, x.dim());
        List<Tensor> parts = new ArrayList<>();
        for (int i = 0; i < x.size(at); i++) {
            parts.add(select(x, at, i));
        }
        return parts;
    }

    /** Axes {@code startDim} to {@code endDim} (both included) made one. */
    static Tensor flatten(Tensor x, int startDim, int endDim) {
        int[] own = sizes(x);
        if (own.length == 0) {
            return x.reshape(1);
        }
        int first = axis(startDim, own.length);
        int last = axis(endDim, own.length);
        if (first > last) {
            throw new IllegalArgumentException("flatten: the start axis " + startDim + " comes after the end axis "
                                               + endDim);
        }
        int[] out = new int[own.length - (last - first)];
        int o = 0;
        for (int d = 0; d < own.length; d++) {
            if (d <= first || d > last) {
                out[o++] = own[d];
            } else {
                out[o - 1] *= own[d];
            }
        }
        return x.reshape(out);
    }

    /** One axis made into several of the given sizes; one of them may be -1 (PyTorch: {@code x.unflatten}). */
    static Tensor unflatten(Tensor x, int dim, int... sizes) {
        int[] own = sizes(x);
        int at = axis(dim, own.length);
        int known = 1;
        int unknown = -1;
        for (int k = 0; k < sizes.length; k++) {
            if (sizes[k] == -1 && unknown < 0) {
                unknown = k;
            } else {
                known *= sizes[k];
            }
        }
        int[] parts = sizes.clone();
        if (unknown >= 0 && known != 0) {
            parts[unknown] = own[at] / known;
        }
        int product = 1;
        for (int size : parts) {
            product *= size;
        }
        if (product != own[at] || sizes.length == 0) {
            throw new IllegalArgumentException("unflatten: " + Arrays.toString(sizes) + " does not make an axis of "
                                               + "size " + own[at]);
        }
        int[] out = new int[own.length - 1 + parts.length];
        System.arraycopy(own, 0, out, 0, at);
        System.arraycopy(parts, 0, out, at, parts.length);
        System.arraycopy(own, at + 1, out, at + parts.length, own.length - at - 1);
        return x.reshape(out);
    }

    // ----- picking and placing by index tensors

    /** The places held by an INT64 index tensor, each checked against an axis of size {@code n}. */
    private static int[] places(Tensor index, int n, String operation) {
        if (index.dtype() != DType.INT64) {
            throw new IllegalArgumentException(operation + " needs an INT64 index, as in PyTorch; this one is "
                                               + index.dtype());
        }
        long[] values = index.toLongArray();
        int[] places = new int[values.length];
        for (int i = 0; i < values.length; i++) {
            long v = values[i] < 0 ? values[i] + n : values[i];
            if (v < 0 || v >= n) {
                throw new IndexOutOfBoundsException(operation + ": index " + values[i] + " in an axis of size " + n);
            }
            places[i] = (int) v;
        }
        return places;
    }

    /** {@link Tensor#indexSelect(int, int[])} with an INT64 tensor of one axis as the index. */
    static Tensor indexSelect(Tensor x, int dim, Tensor index) {
        if (index.dim() > 1) {
            throw new IllegalArgumentException("indexSelect needs an index of one axis; this one has shape "
                                               + index.shape());
        }
        int n = x.dim() == 0 ? 1 : x.size(axis(dim, x.dim()));
        return x.indexSelect(dim, places(index, n, "indexSelect"));
    }

    /** Checks an index for gather and scatter: as many axes, no bigger than {@code limit} except along the axis. */
    private static void fits(Tensor index, int at, int[] limit, String operation, String what) {
        int[] own = sizes(index);
        if (own.length != limit.length) {
            throw new IllegalArgumentException(operation + ": the index has " + own.length + " axes, " + what + " "
                                               + limit.length);
        }
        for (int d = 0; d < own.length; d++) {
            if (d != at && own[d] > limit[d]) {
                throw new IllegalArgumentException(operation + ": the index has shape " + index.shape()
                                                   + ", bigger than " + what + " " + Arrays.toString(limit)
                                                   + " outside axis " + at);
            }
        }
    }

    /**
     * out[i][j] = x[index[i][j]][j] for dim 0, and so on (PyTorch: {@code torch.gather(x, dim, index)}). The result
     * has the shape of the index.
     */
    static Tensor gather(Tensor x, int dim, Tensor index) {
        int[] own = sizes(x);
        int at = axis(dim, own.length);
        fits(index, at, own, "gather", "the input");
        int[] picks = places(index, own[at], "gather");
        int[] strides = strides(own);
        int[] k = {0};
        return Wide.pick(x, index.shape(), map(index.shape(), place -> {
            int[] named = place.clone();
            named[at] = picks[k[0]++];
            return offset(named, strides);
        }));
    }

    /** For each number of the index, the place in x it names: its own place with the index's number along the axis. */
    private static int[] targets(Tensor x, int at, Tensor index, String operation) {
        int[] own = sizes(x);
        fits(index, at, own, operation, "the input");
        int[] picks = places(index, own[at], operation);
        int[] strides = strides(own);
        int[] k = {0};
        return map(index.shape(), place -> {
            int[] named = place.clone();
            named[at] = picks[k[0]++];
            return offset(named, strides);
        });
    }

    /** For each number of the index, the place of the number of src at the same place. */
    private static int[] sourcesIn(Tensor src, Tensor index, String operation) {
        int[] own = sizes(src);
        fits(index, -1, own, operation, "src");
        int[] strides = strides(own);
        return map(index.shape(), place -> offset(place, strides));
    }

    /**
     * A copy of x with src's numbers placed where the index says: for dim 0, out[index[i][j]][j] = src[i][j]
     * (PyTorch: {@code x.scatter(dim, index, src)}). With {@code add}, they are added instead
     * ({@code x.scatter_add}). When one place is named twice without add, the last one wins (PyTorch does not say
     * which). The gradient of x is 0 where a number was replaced; src gets the gradient of the place it went to.
     */
    static Tensor scatter(Tensor x, int dim, Tensor index, Tensor src, boolean add) {
        String operation = add ? "scatterAdd" : "scatter";
        if (src.dtype() != x.dtype()) {
            throw new IllegalArgumentException(operation + " needs src of the same kind, as in PyTorch: " + x.dtype()
                                               + " and " + src.dtype());
        }
        int at = axis(dim, x.dim());
        int[] to = targets(x, at, index, operation);
        int[] from = sourcesIn(src, index, operation);
        double[] xs = Wide.of(x);
        double[] ss = Wide.of(src);
        double[] y = xs.clone();
        boolean[] replaced = new boolean[y.length];
        for (int k = 0; k < to.length; k++) {
            y[to[k]] = add ? y[to[k]] + ss[from[k]] : ss[from[k]];
            replaced[to[k]] = true;
        }
        int srcCount = ss.length;
        return Tensor.result(y, x.dtype(), x.shape(), new Tensor[] {x, src}, g -> {
            double[] gx = g.clone();
            if (!add) {
                for (int i = 0; i < gx.length; i++) {
                    gx[i] = replaced[i] ? 0.0 : gx[i];
                }
            }
            double[] gs = new double[srcCount];
            for (int k = 0; k < to.length; k++) {
                gs[from[k]] = g[to[k]];
            }
            return new double[][] {gx, gs};
        });
    }

    /** {@link #scatter} of one number to every place the index names (PyTorch: {@code x.scatter(dim, index, value)}). */
    static Tensor scatter(Tensor x, int dim, Tensor index, double value) {
        int at = axis(dim, x.dim());
        int[] to = targets(x, at, index, "scatter");
        double[] y = Wide.of(x).clone();
        boolean[] replaced = new boolean[y.length];
        for (int place : to) {
            y[place] = value;
            replaced[place] = true;
        }
        return Tensor.result(y, x.dtype(), x.shape(), new Tensor[] {x}, g -> {
            double[] gx = g.clone();
            for (int i = 0; i < gx.length; i++) {
                gx[i] = replaced[i] ? 0.0 : gx[i];
            }
            return new double[][] {gx};
        });
    }

    /** The numbers where the mask is true, as one axis; the mask and x broadcast (PyTorch: {@code x[mask]}). */
    static Tensor maskedSelect(Tensor x, Tensor mask) {
        if (mask.dtype() != DType.BOOL) {
            throw new IllegalArgumentException("maskedSelect needs a true/false mask; this one is " + mask.dtype());
        }
        Shape out = x.shape().broadcast(mask.shape());
        int[] fromX = Broadcast.sources(x.shape(), out);
        int[] fromMask = Broadcast.sources(mask.shape(), out);
        double[] flags = Wide.of(mask);
        int[] picked = new int[out.count()];
        int n = 0;
        for (int i = 0; i < picked.length; i++) {
            if (flags[fromMask[i]] != 0) {
                picked[n++] = fromX[i];
            }
        }
        return Wide.pick(x, Shape.of(n), Arrays.copyOf(picked, n));
    }

    /** The places of the numbers that are not 0, one row per number, one column per axis (INT64). */
    static Tensor nonzero(Tensor x) {
        int[] own = sizes(x);
        double[] xs = Wide.of(x);
        List<int[]> found = new ArrayList<>();
        map(x.shape(), place -> {
            found.add(place.clone());
            return 0;
        });
        double[] rows = new double[xs.length * own.length];
        int n = 0;
        for (int i = 0; i < xs.length; i++) {
            if (xs[i] != 0) {
                int[] place = found.get(i);
                for (int d = 0; d < own.length; d++) {
                    rows[n * own.length + d] = place[d];
                }
                n++;
            }
        }
        return Tensor.result(Arrays.copyOf(rows, n * own.length), DType.INT64, Shape.of(n, own.length),
                             new Tensor[0], g -> new double[0][]);
    }

    // ----- triangles and diagonals

    /**
     * The lower (or upper) triangle of the last two axes; the rest is 0 (PyTorch: {@code torch.tril(x, k)},
     * {@code torch.triu}). k moves the edge: k = 1 keeps one diagonal more above the main one, k = -1 one less.
     */
    static Tensor triangle(Tensor x, int k, boolean lower) {
        int[] own = sizes(x);
        if (own.length < 2) {
            throw new IllegalArgumentException((lower ? "tril" : "triu") + " needs at least 2 axes; this tensor has "
                                               + own.length);
        }
        int rows = own[own.length - 2];
        int cols = own[own.length - 1];
        double[] xs = Wide.of(x);
        boolean[] keep = new boolean[xs.length];
        double[] y = new double[xs.length];
        for (int i = 0; i < y.length; i++) {
            int c = i % cols;
            int r = i / cols % rows;
            keep[i] = lower ? c - r <= k : c - r >= k;
            y[i] = keep[i] ? xs[i] : 0.0;
        }
        return Tensor.result(y, x.dtype(), x.shape(), new Tensor[] {x}, g -> {
            double[] back = new double[g.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = keep[i] ? g[i] : 0.0;
            }
            return new double[][] {back};
        });
    }

    /**
     * The numbers on a diagonal of two axes, as a last axis (PyTorch: {@code torch.diagonal(x, offset, dim1,
     * dim2)}). A positive offset is above the main diagonal.
     */
    static Tensor diagonal(Tensor x, int offset, int dim1, int dim2) {
        int[] own = sizes(x);
        int a = axis(dim1, own.length);
        int b = axis(dim2, own.length);
        if (a == b) {
            throw new IllegalArgumentException("diagonal needs two different axes");
        }
        int length = Math.max(0, offset >= 0 ? Math.min(own[a], own[b] - offset) : Math.min(own[a] + offset, own[b]));
        int[] out = new int[own.length - 1];
        int o = 0;
        for (int d = 0; d < own.length; d++) {
            if (d != a && d != b) {
                out[o++] = own[d];
            }
        }
        out[o] = length;
        int[] strides = strides(own);
        int[] full = new int[own.length];
        return Wide.pick(x, Shape.of(out), map(Shape.of(out), place -> {
            int k = place[place.length - 1];
            for (int d = 0, p = 0; d < full.length; d++) {
                if (d != a && d != b) {
                    full[d] = place[p++];
                }
            }
            full[a] = offset >= 0 ? k : k - offset;
            full[b] = offset >= 0 ? k + offset : k;
            return offset(full, strides);
        }));
    }

    /**
     * PyTorch's {@code torch.diag(x, k)}: from one axis, a square table with x on diagonal k and 0 elsewhere; from
     * a table, its diagonal k.
     */
    static Tensor diag(Tensor x, int k) {
        if (x.dim() == 2) {
            return diagonal(x, k, 0, 1);
        }
        if (x.dim() != 1) {
            throw new IllegalArgumentException("diag needs 1 or 2 axes; this tensor has " + x.dim());
        }
        int n = x.size(0);
        int side = n + Math.abs(k);
        int[] at = new int[n];
        for (int i = 0; i < n; i++) {
            at[i] = k >= 0 ? i * side + i + k : (i - k) * side + i;
        }
        double[] y = new double[side * side];
        double[] xs = Wide.of(x);
        for (int i = 0; i < n; i++) {
            y[at[i]] = xs[i];
        }
        return Tensor.result(y, x.dtype(), Shape.of(side, side), new Tensor[] {x}, g -> {
            double[] back = new double[n];
            for (int i = 0; i < n; i++) {
                back[i] = g[at[i]];
            }
            return new double[][] {back};
        });
    }
}
