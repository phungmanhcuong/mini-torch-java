package minitorch;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.UnaryOperator;

/**
 * An array of 32-bit numbers that remembers how it was made, so that a loss can send gradients back to it
 * (PyTorch: {@code torch.Tensor}).
 *
 * <p>Training needs, for every weight, its gradient: how much the loss would change if that weight changed a little.
 * This class finds gradients the way PyTorch does ("automatic differentiation"), in a small way:
 *
 * <ol>
 *   <li>An operation on tensors makes a new Tensor that keeps its inputs (its "parents") and a small function,
 *       {@link PassBack}. (Not when gradients are off or no input wants one. And squeeze, t and transpose
 *       hand back the tensor itself when they have nothing to change, so the result is that same tensor, weight
 *       or not; PyTorch makes a new view object there. The numbers and the gradients that reach the weights are
 *       the same.) Given the new tensor's gradient, it returns a gradient for each parent: the chain rule,
 *       written out once for each operation.</li>
 *   <li>{@code loss.backward()} visits every tensor that led to the loss, from the loss back to the weights, and adds
 *       up the gradients that reach each one. A weight's gradient ends up in {@code weight.grad()}.</li>
 * </ol>
 *
 * The numbers sit in one flat array, row after row (the last index changes fastest), as in PyTorch and NumPy.
 *
 * <p>The numbers are 32-bit floats unless another kind is asked for ({@link DType}: 64-bit floats, whole numbers,
 * true/false). A 32-bit tensor keeps a {@code float[]} and runs the fast loops of this class; the other kinds keep
 * their numbers as 64-bit floats and run the plain loops of {@link Wide}.
 *
 * <p>What differs from PyTorch: the layers take whole numbers (token ids, class numbers) as {@code int[]}. A
 * tensor's numbers change only by the in-place operations ({@code add_} and the like, see {@link InPlace}) and by
 * an optimizer or the weight-filling helpers writing into {@link #data()}; a tensor made by reshape, flatten,
 * unsqueeze, squeeze or detach reads the same array, so it sees such a change. (transpose, t and permute copy,
 * except where they hand back the tensor itself.)
 */
public class Tensor {
    /**
     * Given a tensor's gradient, one gradient (or null) per parent. It must not change the gradient it is given, and
     * the arrays it returns are handed over: it must not keep or change them afterwards (it may return the array it
     * was given).
     */
    public interface PassBack {
        float[][] apply(float[] grad);
    }

    /**
     * {@link PassBack} for an operation that works on any kind of number: the gradients are 64-bit arrays, whatever
     * the tensor and its parents hold. The same rules: do not change the gradient given, hand over what is returned.
     */
    public interface WideBack {
        double[][] apply(double[] grad);
    }

    /**
     * y = f(x) for the numbers from start to end. Each operation brings its own loop: Java then compiles that loop
     * on its own, and turns the simple ones into vector instructions (one call per number would prevent that).
     */
    private interface Unary {
        void apply(float[] x, float[] y, int start, int end);
    }

    /** A result worked out from its two inputs, for the numbers from start to end. */
    private interface Binary {
        void apply(float[] a, float[] b, float[] y, int start, int end);
    }

    /**
     * The chain rule for one number: from the gradient g that arrives and two numbers of the operation (its two
     * inputs, or its input and its result), the gradient to pass back. Written out per operation, not as "g times a
     * slope", so that each one can use the form that neither overflows nor turns 0 times infinity into a NaN.
     */
    private interface Back {
        void apply(float[] g, float[] a, float[] b, float[] back, int start, int end);
    }

    /** The gradient passes through as it is (add; the first side of sub): no new array is needed. */
    private static final Back AS_IT_IS = null;

    /** The loops along one axis: {@code outer} blocks, each of {@code along} steps, each of {@code inner} numbers. */
    record Axis(int at, int outer, int along, int inner) {
        int index(int o, int k, int i) {
            return (o * along + k) * inner + i;
        }
    }

    private static final int SUM_PIECE = 4096;
    private static final Tensor[] NO_PARENTS = new Tensor[0];
    private static final boolean[] NO_FLAGS = new boolean[0];
    /** Per thread, as in PyTorch: switching gradients off in one thread does not switch them off in another. */
    static final ThreadLocal<Boolean> GRADIENTS_ON = ThreadLocal.withInitial(() -> Boolean.TRUE);

    /** The numbers of a FLOAT32 tensor, row after row; null for the other kinds. Weights are changed in place. */
    private final float[] data;
    /** The numbers of a tensor that is not FLOAT32, as 64-bit floats; null for FLOAT32. */
    private final double[] wide;
    private final DType dtype;
    private final Shape shape;
    /** The gradient after a backward pass (weights and inputs only), or null: a float[], or a double[] when wide. */
    private Object grad;
    /** Whether a gradient is wanted. Weights set it (Parameter, a subclass); operations pass it on. */
    private boolean requiresGrad;
    private Tensor[] parents = NO_PARENTS;
    /** For each parent, whether it wanted a gradient when this tensor was made: a later change does not count. */
    private boolean[] wanted = NO_FLAGS;
    private PassBack passBack;
    private WideBack wideBack;
    /** registerHook's functions, or null; retainGrad's wish to keep the gradient of a tensor that is not a leaf. */
    private List<UnaryOperator<Tensor>> hooks;
    private boolean retainsGrad;
    /** The arrays this tensor's backward step may read and their versions then (see Versions); null for a leaf. */
    private Versions.Saved saved;

    /** The numbers, row after row, in this shape. The array is used as it is, not copied. */
    public Tensor(float[] data, int... shape) {
        this(data, Shape.of(shape));
    }

    public Tensor(float[] data, Shape shape) {
        if (data.length != shape.count()) {
            throw new IllegalArgumentException("the shape " + shape + " does not hold " + data.length + " numbers");
        }
        this.data = data;
        this.wide = null;
        this.dtype = DType.FLOAT32;
        this.shape = shape;
    }

    /** A tensor that is not FLOAT32, around its 64-bit numbers. */
    private Tensor(double[] wide, DType dtype, Shape shape) {
        if (wide.length != shape.count()) {
            throw new IllegalArgumentException("the shape " + shape + " does not hold " + wide.length + " numbers");
        }
        this.data = null;
        this.wide = wide;
        this.dtype = dtype;
        this.shape = shape;
    }

    /**
     * A tensor of any kind from 64-bit numbers, row after row. For FLOAT32 they are copied into 32-bit floats; for
     * the other kinds the array is used as it is, not copied, and its numbers must fit the kind (whole numbers for
     * INT64, 1 or 0 for BOOL): {@link Torch#tensor(double[], int...)} and {@link #to} make sure of that.
     */
    static Tensor ofWide(double[] values, DType dtype, Shape shape) {
        return dtype == DType.FLOAT32 ? new Tensor(Wide.narrow(values), shape) : new Tensor(values, dtype, shape);
    }

    /** One number, shape (). */
    public static Tensor scalar(float value) {
        return new Tensor(new float[] {value});
    }

    public static Tensor zeros(int... shape) {
        return zeros(Shape.of(shape));
    }

    public static Tensor zeros(Shape shape) {
        return new Tensor(new float[shape.count()], shape);
    }

    // ----- gradients on and off

    /** Inside {@code try (var off = Torch.noGrad()) {...}} operations keep no parents: faster, less memory. */
    public static final class NoGrad implements AutoCloseable {
        private final boolean before = GRADIENTS_ON.get();

        NoGrad() {
            GRADIENTS_ON.set(Boolean.FALSE);
        }

        @Override
        public void close() {
            if (before) {
                GRADIENTS_ON.remove();  // back to the default (on); the thread keeps no value of its own
            } else {
                GRADIENTS_ON.set(Boolean.FALSE);
            }
        }
    }

    /**
     * The tensor an operation returns. It remembers its parents and its pass-back function only when a gradient is
     * wanted: gradients are on, and at least one parent needs one. It is public so that new operations can be
     * written outside this package, as the image layers are.
     */
    public static Tensor result(float[] data, Shape shape, Tensor[] parents, PassBack passBack) {
        Tensor out = new Tensor(data, shape);
        if (GRADIENTS_ON.get()) {
            boolean[] flags = new boolean[parents.length];
            boolean any = false;
            for (int p = 0; p < parents.length; p++) {
                flags[p] = parents[p].requiresGrad;
                any |= flags[p];
            }
            if (any) {
                out.requiresGrad = true;
                out.parents = parents;
                out.wanted = flags;
                out.passBack = passBack;
                out.saved = Versions.record(data, parents);
            }
        }
        return out;
    }

    /**
     * {@link #result(float[], Shape, Tensor[], PassBack)} for any kind of number: the numbers and the gradients are
     * 64-bit arrays. The numbers are made to fit the kind first (see {@link DType#cast}). A result that is not
     * floating-point never wants a gradient, and a parent that is not floating-point never gets one.
     */
    public static Tensor result(double[] values, DType dtype, Shape shape, Tensor[] parents, WideBack back) {
        if (dtype == DType.BOOL || dtype == DType.INT64) {
            for (int i = 0; i < values.length; i++) {
                values[i] = dtype.cast(values[i]);
            }
        }
        return made(values, dtype, shape, parents, back);
    }

    /** result() for numbers that fit the kind already, as they do when an operation only moves them around. */
    static Tensor made(double[] values, DType dtype, Shape shape, Tensor[] parents, WideBack back) {
        Tensor out = ofWide(values, dtype, shape);
        if (dtype.isFloatingPoint() && GRADIENTS_ON.get()) {
            boolean[] flags = new boolean[parents.length];
            boolean any = false;
            for (int p = 0; p < parents.length; p++) {
                flags[p] = parents[p].requiresGrad;
                any |= flags[p];
            }
            if (any) {
                out.requiresGrad = true;
                out.parents = parents;
                out.wanted = flags;
                out.wideBack = back;
                out.saved = Versions.record(out.array(), parents);
            }
        }
        return out;
    }

    // ----- looking at a tensor

    public Shape shape() {
        return shape;
    }

    /** The size along one axis; -1 is the last axis (PyTorch: {@code x.size(dim)}). */
    public int size(int dim) {
        return shape.dim(dim);
    }

    /** How many axes (PyTorch: {@code x.dim()}). */
    public int dim() {
        return shape.rank();
    }

    /** How many numbers (PyTorch: {@code x.numel()}). */
    public int numel() {
        return shape.count();
    }

    /** The kind of number this tensor holds (PyTorch: {@code x.dtype}). */
    public DType dtype() {
        return dtype;
    }

    /** The 32-bit array, or null when the tensor is not FLOAT32; for this package's own loops. */
    float[] narrowData() {
        return data;
    }

    /** The 64-bit array, or null when the tensor is FLOAT32; for this package's own loops. */
    double[] wideData() {
        return wide;
    }

    /**
     * The numbers, row after row. This is the tensor's own array, not a copy: the operations read it, and the
     * optimizer changes a weight's numbers in it. So the rule is: read it; only an optimizer (or code that fills a
     * new weight) writes to it, and never between a forward pass and its backward pass.
     */
    public float[] data() {
        if (data == null) {
            throw new IllegalStateException("data() is the float[] of a FLOAT32 tensor; this one is " + dtype
                                            + ": use toDoubleArray(), toLongArray() or toBooleanArray()");
        }
        return data;
    }

    /** The numbers as a new array of 64-bit floats, whatever the kind (true is 1, false is 0). */
    public double[] toDoubleArray() {
        return wide != null ? wide.clone() : Wide.widen(data);
    }

    /** The numbers as a new array of 32-bit floats, whatever the kind. */
    public float[] toFloatArray() {
        return wide != null ? Wide.narrow(wide) : data.clone();
    }

    /** The numbers as a new array of whole numbers: a fraction is cut off, toward 0. */
    public long[] toLongArray() {
        long[] out = new long[numel()];
        for (int i = 0; i < out.length; i++) {
            out[i] = (long) (wide != null ? wide[i] : data[i]);
        }
        return out;
    }

    /** {@link #toLongArray} as {@code int}: what the layers take as class numbers and token ids. */
    public int[] toIntArray() {
        int[] out = new int[numel()];
        for (int i = 0; i < out.length; i++) {
            out[i] = (int) (wide != null ? wide[i] : data[i]);
        }
        return out;
    }

    /** The numbers as true (anything but 0) or false (0). */
    public boolean[] toBooleanArray() {
        boolean[] out = new boolean[numel()];
        for (int i = 0; i < out.length; i++) {
            out[i] = (wide != null ? wide[i] : data[i]) != 0;
        }
        return out;
    }

    /**
     * The same numbers as another kind (PyTorch: {@code x.to(torch.float64)}, {@code x.double()}, {@code x.long()}).
     * This tensor itself when it has that kind already, as in PyTorch. Between the two floating-point kinds the
     * gradient passes through; a whole-number or true/false result has none.
     */
    public Tensor to(DType kind) {
        if (kind == dtype) {
            return this;
        }
        double[] values = toDoubleArray();
        return result(values, kind, shape, new Tensor[] {this}, g -> new double[][] {g});
    }

    /** The gradient after a backward pass, as a tensor of the same shape and kind; null when there is none. */
    public Tensor grad() {
        if (grad == null) {
            return null;
        }
        return grad instanceof float[] narrow ? new Tensor(narrow, shape) : new Tensor((double[]) grad, dtype, shape);
    }

    /** Forgets the gradient, so that the next backward pass starts from nothing (PyTorch: {@code x.grad = None}). */
    public void zeroGrad() {
        grad = null;
    }

    public boolean requiresGrad() {
        return requiresGrad;
    }

    /**
     * Says whether this tensor wants a gradient, and returns this same tensor (PyTorch:
     * {@code x.requires_grad_(True)}). It changes the tensor itself, not a copy. A tensor that an operation made
     * from inputs that want a gradient follows them: it cannot be switched off (use detach()), and switching it on
     * changes nothing. Switching on counts for operations done after it, not for results made before; a tensor
     * that is switched off collects no gradient from then on.
     */
    public Tensor requiresGrad(boolean wanted) {
        if (wanted && !dtype.isFloatingPoint()) {
            throw new IllegalStateException("only a floating-point tensor can want a gradient; this one is " + dtype);
        }
        if (hasHistory()) {
            if (!wanted) {
                throw new IllegalStateException("a tensor made by an operation follows its inputs; use detach() to "
                                                + "cut it off");
            }
            return this;
        }
        requiresGrad = wanted;
        return this;
    }

    /**
     * Whether this tensor is a leaf of the graph: made by hand or by an operation that kept no history (PyTorch:
     * {@code x.is_leaf}). Only leaves get a .grad from backward(), unless {@link #retainGrad} asks for it.
     */
    public boolean isLeaf() {
        return !hasHistory();
    }

    /** Keeps the gradient of this tensor, made by an operation, in its .grad as well (PyTorch: retain_grad()). */
    public Tensor retainGrad() {
        if (!requiresGrad) {
            throw new IllegalStateException("retainGrad() needs a tensor that wants a gradient");
        }
        retainsGrad = hasHistory();  // a leaf keeps its gradient anyway
        return this;
    }

    /** Whether backward() keeps this tensor's gradient in its .grad (PyTorch: {@code x.retains_grad}). */
    public boolean retainsGrad() {
        return retainsGrad;
    }

    /**
     * A function that sees this tensor's gradient during backward() and may give another one of the same shape to
     * use instead, or null to keep it (PyTorch: {@code x.register_hook(fn)}).
     */
    public RemovableHandle registerHook(UnaryOperator<Tensor> hook) {
        if (!requiresGrad) {
            throw new IllegalStateException("a hook needs a tensor that wants a gradient, as in PyTorch");
        }
        if (hooks == null) {
            hooks = new ArrayList<>();
        }
        hooks.add(hook);
        List<UnaryOperator<Tensor>> mine = hooks;
        return () -> mine.remove(hook);
    }

    /** The array of numbers itself, float[] or double[]: what tensors sharing numbers have in common. */
    Object array() {
        return data != null ? data : wide;
    }

    /** How often this tensor's numbers were changed in place (PyTorch: {@code x._version}). */
    public int version() {
        return Versions.of(array());
    }

    /**
     * Notes that this tensor's backward step never reads its own numbers and that it shares them with nobody (a copy
     * made by moving numbers), so changing them in place later is fine.
     */
    Tensor ownNotRead() {
        if (saved != null) {
            saved = saved.withoutOwn();
        }
        return this;
    }

    /** A tensor with this one's history and a copy of its numbers: what an in-place operation works from. */
    Tensor snapshot() {
        Tensor old = wide != null ? new Tensor(wide.clone(), dtype, shape) : new Tensor(data.clone(), shape);
        old.requiresGrad = requiresGrad;
        old.parents = parents;
        old.wanted = wanted;
        old.passBack = passBack;
        old.wideBack = wideBack;
        old.saved = saved;
        return old;
    }

    /** The numbers of r written into this tensor's own array; with {@code history}, r's history too. */
    void takeOver(Tensor r, boolean history) {
        if (data != null) {
            float[] values = r.toFloatArray();
            System.arraycopy(values, 0, data, 0, values.length);
        } else {
            double[] values = r.toDoubleArray();
            for (int i = 0; i < values.length; i++) {
                wide[i] = dtype.cast(values[i]);
            }
        }
        if (history) {
            requiresGrad = r.requiresGrad;
            parents = r.parents;
            wanted = r.wanted;
            passBack = r.passBack;
            wideBack = r.wideBack;
            saved = r.saved;
        }
        Versions.bump(array());
    }

    /** Whether an operation made this tensor from inputs that want a gradient (PyTorch: {@code x.grad_fn} is set). */
    private boolean hasHistory() {
        return passBack != null || wideBack != null;
    }

    /** The one number of a one-number tensor, as a 32-bit float. */
    public float item() {
        return (float) itemDouble();
    }

    /** The one number of a one-number tensor of any kind, as a 64-bit float (true is 1, false is 0). */
    public double itemDouble() {
        if (numel() != 1) {
            throw new IllegalStateException("item() needs a tensor of one number; this one has shape " + shape);
        }
        return wide != null ? wide[0] : data[0];
    }

    /** The same numbers, as a tensor that remembers nothing: no gradient flows through it. */
    public Tensor detach() {
        return wide != null ? new Tensor(wide, dtype, shape) : new Tensor(data, shape);
    }

    // ----- the backward pass

    /** backward() of a one-number tensor (a loss): its gradient is 1. */
    public void backward() {
        if (numel() != 1) {
            throw new IllegalStateException("backward() without a gradient needs a tensor of one number; this one has"
                                            + " shape " + shape);
        }
        backward(wide != null ? (Object) new double[] {1.0} : new float[] {1f}, null);
    }

    /** backward() from a tensor of any shape: the gradient to start from has the same shape. */
    public void backward(Tensor gradient) {
        if (!gradient.shape.equals(shape)) {
            throw new IllegalArgumentException("the gradient has shape " + gradient.shape + ", but this tensor has "
                                               + shape);
        }
        backward(wide != null ? (Object) gradient.toDoubleArray() : gradient.toFloatArray(), null);
    }

    /**
     * The gradients of this tensor with respect to {@code inputs}, without touching anybody's .grad
     * ({@link Autograd#grad}). {@code gradient} is the gradient to start from, or null for a one-number tensor.
     * An input that this tensor does not depend on gets null.
     */
    Tensor[] gradients(Tensor gradient, Tensor[] inputs) {
        if (gradient == null && numel() != 1) {
            throw new IllegalStateException("a gradient to start from is needed unless the tensor is one number; "
                                            + "this one has shape " + shape);
        }
        Tensor start = gradient != null ? gradient : new Tensor(new float[] {1f}, shape);
        if (!start.shape.equals(shape)) {
            throw new IllegalArgumentException("the gradient has shape " + start.shape + ", but this tensor has "
                                               + shape);
        }
        Map<Tensor, Object> asked = new IdentityHashMap<>();
        for (Tensor input : inputs) {
            if (!input.requiresGrad) {
                throw new IllegalArgumentException("one of the inputs does not want a gradient");
            }
            asked.put(input, null);
        }
        backward(wide != null ? (Object) start.toDoubleArray() : start.toFloatArray(), asked);
        Tensor[] found = new Tensor[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            Object reached = asked.get(inputs[i]);
            if (reached != null) {
                found[i] = reached instanceof float[] narrow ? new Tensor(narrow.clone(), inputs[i].shape)
                    : new Tensor(((double[]) reached).clone(), inputs[i].dtype, inputs[i].shape);
            }
        }
        return found;
    }

    /**
     * Sends gradients from this tensor back to every tensor it came from. Each tensor that requires a gradient and
     * was not made by an operation (a weight) collects its gradient in .grad, added to any gradient already there.
     * The tensors in between pass their gradient on and keep none, as in PyTorch.
     *
     * <p>Why the order matters: if a weight is used twice, it must wait until both uses have passed their gradients
     * back; {@code waiting} adds them up. Going through {@link #inOrder()} backwards makes sure of that.
     *
     * <p>With {@code asked} (PyTorch: {@code torch.autograd.grad}) nobody's .grad changes: the gradient that reaches
     * each tensor of that map is put into the map instead.
     */
    private void backward(Object gradient, Map<Tensor, Object> asked) {
        if (!requiresGrad) {
            throw new IllegalStateException("backward() needs a tensor that leads back to weights; this one was made "
                                            + "without gradients (inside noGrad(), by detach(), or from plain numbers)");
        }
        Map<Tensor, Object> waiting = new IdentityHashMap<>();  // gradients that reached a tensor, not passed on yet
        Set<Object> kept = Collections.newSetFromMap(new IdentityHashMap<>());  // arrays a weight has kept as its own
        waiting.put(this, gradient);  // an array of this call's own
        List<Tensor> order = inOrder();
        for (int i = order.size() - 1; i >= 0; i--) {  // from the loss back toward the weights
            Tensor node = order.get(i);
            Object nodeGrad = waiting.remove(node);
            if (nodeGrad == null) {
                continue;
            }
            if (node.hooks != null) {
                nodeGrad = Hooks.apply(node.hooks, nodeGrad, node.shape, node.dtype);
            }
            if (asked != null && asked.containsKey(node)) {
                asked.put(node, nodeGrad);
            }
            if (!node.hasHistory()) {  // a weight or an input: keep its gradient, always in an array of its own
                // not if it was switched off since the operation, as in PyTorch
                if (asked == null && node.requiresGrad) {
                    // One array can arrive at two weights (a + b hands the same gradient to both): the first one
                    // keeps it, the second one gets a copy.
                    node.grad = node.grad != null ? plus(node.grad, nodeGrad)
                                                  : kept.add(nodeGrad) ? nodeGrad : Wide.copy(nodeGrad);
                }
                continue;
            }
            if (node.retainsGrad && asked == null) {
                node.grad = node.grad != null ? plus(node.grad, nodeGrad) : Wide.copy(nodeGrad);
            }
            Versions.check(node.saved);
            Object[] parentGrads = node.passBack(nodeGrad);
            for (int p = 0; p < node.parents.length; p++) {
                Tensor parent = node.parents[p];
                if (parentGrads[p] != null && node.wanted[p]) {
                    Object before = waiting.get(parent);
                    waiting.put(parent, before == null ? parentGrads[p] : plus(before, parentGrads[p]));
                }
            }
        }
    }

    /**
     * This tensor's gradient passed back to its parents: each parent gets an array of its own kind (float[] for a
     * FLOAT32 parent, double[] otherwise), or null.
     */
    private Object[] passBack(Object nodeGrad) {
        if (passBack != null) {  // a fast 32-bit operation: this tensor and its parents are all FLOAT32
            return passBack.apply((float[]) nodeGrad);
        }
        double[][] back = wideBack.apply(nodeGrad instanceof float[] narrow ? Wide.widen(narrow) : (double[]) nodeGrad);
        Object[] typed = new Object[back.length];
        for (int p = 0; p < back.length; p++) {
            typed[p] = back[p] != null && parents[p].wide == null ? Wide.narrow(back[p]) : back[p];
        }
        return typed;
    }

    /** A new array: a + b, number by number. (Never in place: one gradient array can be handed to two parents.) */
    private static Object plus(Object a, Object b) {
        return a instanceof float[] narrow ? plus(narrow, (float[]) b) : Wide.plus((double[]) a, (double[]) b);
    }

    private static float[] plus(float[] a, float[] b) {
        float[] sum = new float[a.length];
        Threads.parallelFor(sum.length, Threads.PIECE, (start, end) -> {
            for (int i = start; i < end; i++) {
                sum[i] = a[i] + b[i];
            }
        });
        return sum;
    }

    /**
     * Every tensor that led here and needs a gradient, each one after all the tensors it was made from (a
     * "topological order"). A loop, not recursion: a deep model makes thousands of tensors.
     */
    private List<Tensor> inOrder() {
        List<Tensor> order = new ArrayList<>();
        Set<Tensor> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        Deque<Object[]> stack = new ArrayDeque<>();  // (tensor, finished?)
        stack.push(new Object[] {this, Boolean.FALSE});
        while (!stack.isEmpty()) {
            Object[] top = stack.pop();
            Tensor node = (Tensor) top[0];
            if ((Boolean) top[1]) {  // its parents are in `order`: add it now
                order.add(node);
                continue;
            }
            if (!seen.add(node)) {
                continue;
            }
            stack.push(new Object[] {node, Boolean.TRUE});
            for (int p = 0; p < node.parents.length; p++) {
                if (node.wanted[p] && !seen.contains(node.parents[p])) {
                    stack.push(new Object[] {node.parents[p], Boolean.FALSE});
                }
            }
        }
        return order;
    }

    // ----- arithmetic on two tensors, with broadcasting: a smaller tensor is repeated along the axes it lacks

    /**
     * One operation on two tensors, number by number. backA and backB give the gradient of a and of b from the
     * result's gradient; it is then added up over every place where a number of a (or b) was repeated.
     */
    private Tensor binary(Tensor other, Binary f, Back backA, Back backB) {
        Shape out = shape.broadcast(other.shape);
        float[] a = Broadcast.expand(data, shape, out);
        float[] b = Broadcast.expand(other.data, other.shape, out);
        float[] y = new float[out.count()];
        Threads.parallelFor(y.length, Threads.PIECE, (start, end) -> f.apply(a, b, y, start, end));
        boolean forThis = requiresGrad;  // as they are now: the work is skipped for a side that wants no gradient
        boolean forOther = other.requiresGrad;
        return result(y, out, new Tensor[] {this, other}, g -> new float[][] {
            forThis ? Broadcast.reduce(back(g, a, b, backA), out, shape) : null,
            forOther ? Broadcast.reduce(back(g, a, b, backB), out, other.shape) : null});
    }

    /** The gradient to pass back, by the operation's rule. (Gradient arrays are never changed, so one may be shared.) */
    private static float[] back(float[] g, float[] a, float[] b, Back rule) {
        if (rule == AS_IT_IS) {
            return g;
        }
        float[] back = new float[g.length];
        Threads.parallelFor(g.length, Threads.PIECE, (start, end) -> rule.apply(g, a, b, back, start, end));
        return back;
    }

    public Tensor add(Tensor other) {
        if (wide != null || other.wide != null) {
            return WideOps.add(this, other);
        }
        return binary(other, (a, b, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = a[i] + b[i];
            }
        }, AS_IT_IS, AS_IT_IS);
    }

    public Tensor sub(Tensor other) {
        if (wide != null || other.wide != null) {
            return WideOps.sub(this, other);
        }
        return binary(other, (a, b, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = a[i] - b[i];
            }
        }, AS_IT_IS, (g, a, b, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = -g[i];
            }
        });
    }

    public Tensor mul(Tensor other) {
        if (wide != null || other.wide != null) {
            return WideOps.mul(this, other);
        }
        return binary(other, (a, b, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = a[i] * b[i];
            }
        }, (g, a, b, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] * b[i];
            }
        }, (g, a, b, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] * a[i];
            }
        });
    }

    public Tensor div(Tensor other) {
        if (wide != null || other.wide != null) {
            return WideOps.div(this, other);
        }
        // For a: g / b, not g * (1 / b), and for b: a / b / b, not a / (b * b). With a very small or very big b the
        // other forms overflow or round to 0 where the gradient itself still fits in a 32-bit number.
        return binary(other, (a, b, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = a[i] / b[i];
            }
        }, (g, a, b, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] / b[i];
            }
        }, (g, a, b, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = -g[i] * (a[i] / b[i] / b[i]);
            }
        });
    }

    // ----- one tensor, number by number

    /** y = f(x) for every number; rule(g, x, y) is the gradient of x from the gradient g of y. */
    private Tensor unary(Unary f, Back rule) {
        float[] x = data;
        float[] y = new float[x.length];
        Threads.parallelFor(y.length, Threads.PIECE, (start, end) -> f.apply(x, y, start, end));
        return result(y, shape, new Tensor[] {this}, g -> new float[][] {back(g, x, y, rule)});
    }

    // A plain number is taken as a double, so that a.mul(2.5) compiles, and used as a 32-bit float, as PyTorch does.

    public Tensor add(double number) {
        if (wide != null) {
            return WideOps.add(this, number, false);
        }
        float n = (float) number;
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = x[i] + n;
            }
        }, AS_IT_IS);
    }

    public Tensor sub(double number) {
        if (wide != null) {
            return WideOps.sub(this, number, false);
        }
        float n = (float) number;
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = x[i] - n;
            }
        }, AS_IT_IS);
    }

    public Tensor mul(double number) {
        if (wide != null) {
            return WideOps.mul(this, number, false);
        }
        float n = (float) number;
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = x[i] * n;
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] * n;
            }
        });
    }

    public Tensor div(double number) {
        if (wide != null) {
            return WideOps.div(this, number);
        }
        float n = (float) number;
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = x[i] / n;
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] / n;
            }
        });
    }

    // A whole number is taken as a long: whole numbers plus a whole number stay whole (INT64), as in PyTorch, while
    // whole numbers plus 2.5 or 2.0 give FLOAT32. For a floating-point tensor both do the same.

    public Tensor add(long number) {
        return wide != null ? WideOps.add(this, number, true) : add((double) number);
    }

    public Tensor sub(long number) {
        return wide != null ? WideOps.sub(this, number, true) : sub((double) number);
    }

    public Tensor mul(long number) {
        return wide != null ? WideOps.mul(this, number, true) : mul((double) number);
    }

    /** x to a whole power: whole numbers stay whole (INT64), as in PyTorch; a negative power of them is refused. */
    public Tensor pow(long power) {
        return wide != null ? WideOps.pow(this, power, true) : pow((double) power);
    }

    public Tensor neg() {
        if (wide != null) {
            return WideOps.neg(this);
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = -x[i];
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = -g[i];
            }
        });
    }

    /** x to the power p. The slope is p times x to the power p - 1; for p = 0 it is 0 everywhere, as in PyTorch. */
    public Tensor pow(double power) {
        if (wide != null) {
            return WideOps.pow(this, power, false);
        }
        float p = (float) power;
        if (p == 0f) {  // x to the power 0 is 1 everywhere: no gradient at all, whatever arrives (PyTorch does the same)
            float[] ones = new float[data.length];
            Arrays.fill(ones, 1f);
            return result(ones, shape, new Tensor[] {this}, g -> new float[][] {new float[g.length]});
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = (float) Math.pow(x[i], p);
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] * (p * (float) Math.pow(x[i], p - 1.0));
            }
        });
    }

    public Tensor exp() {
        if (wide != null) {
            return WideOps.exp(this);
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = (float) Math.exp(x[i]);
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] * y[i];
            }
        });
    }

    /** The natural logarithm. */
    public Tensor log() {
        if (wide != null) {
            return WideOps.log(this);
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = (float) Math.log(x[i]);
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] / x[i];
            }
        });
    }

    public Tensor sqrt() {
        if (wide != null) {
            return WideOps.sqrt(this);
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = (float) Math.sqrt(x[i]);
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] / (2f * y[i]);
            }
        });
    }

    /** The size of each number without its sign. The slope at 0 is 0, as in PyTorch. */
    public Tensor abs() {
        if (wide != null) {
            return WideOps.abs(this);
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = Math.abs(x[i]);
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] * Math.signum(x[i]);
            }
        });
    }

    /**
     * 0 for a negative number, the number itself otherwise. The slope at 0 is 0, as in PyTorch. A NaN ("not a
     * number", the result of a calculation that went wrong) stays a NaN and has the slope 1, as in PyTorch, so
     * that it is not hidden.
     */
    public Tensor relu() {
        if (wide != null) {
            return WideOps.relu(this);
        }
        float[] x = data;
        float[] y = new float[x.length];
        for (int i = 0; i < y.length; i++) {
            y[i] = x[i] <= 0f ? 0f : x[i];
        }
        return result(y, shape, new Tensor[] {this}, g -> {
            float[] back = new float[g.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = x[i] <= 0f ? 0f : g[i];  // not g * 0: an infinite gradient times 0 would be a NaN
            }
            return new float[][] {back};
        });
    }

    public Tensor tanh() {
        if (wide != null) {
            return WideOps.tanh(this);
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = (float) Math.tanh(x[i]);
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] * (1f - y[i] * y[i]);
            }
        });
    }

    /** 1 / (1 + e^-x): any number becomes a number between 0 and 1. */
    public Tensor sigmoid() {
        if (wide != null) {
            return WideOps.sigmoid(this);
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = (float) (1.0 / (1.0 + Math.exp(-x[i])));
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                back[i] = g[i] * (y[i] * (1f - y[i]));
            }
        });
    }

    /**
     * x times sigmoid(x) (PyTorch: {@code F.silu}): like relu for big numbers, but smooth, and a little below 0 for
     * small negative ones. With s = sigmoid(x), the slope is s + x * s * (1 - s). With Java's vector module both
     * run in 32-bit floats, several numbers per instruction ({@link VectorRows}); without it, one number at a time.
     */
    public Tensor silu() {
        if (wide != null) {
            return WideOps.silu(this);
        }
        if (Matrix.VECTORS) {
            return unary(VectorRows::silu, (g, x, y, back, start, end) -> VectorRows.siluBack(g, x, back, start, end));
        }
        return unary((x, y, start, end) -> {
            for (int i = start; i < end; i++) {
                y[i] = (float) (x[i] / (1.0 + Math.exp(-x[i])));
            }
        }, (g, x, y, back, start, end) -> {
            for (int i = start; i < end; i++) {
                double s = 1.0 / (1.0 + Math.exp(-x[i]));
                back[i] = (float) (g[i] * (s + x[i] * s * (1.0 - s)));
            }
        });
    }

    // ----- the matrix product

    /**
     * The matrix product (PyTorch: {@code a @ b}, {@code torch.matmul}). The last two axes are the rows and columns:
     * (..., m, k) times (..., k, n) gives (..., m, n); the axes in front are broadcast. A tensor with one axis counts
     * as one row on the left, or one column on the right, and that axis is dropped from the result.
     */
    public Tensor matmul(Tensor other) {
        if (dim() == 0 || other.dim() == 0) {
            throw new IllegalArgumentException("matmul needs tensors with at least one axis; use mul for a number");
        }
        Tensor a = dim() == 1 ? unsqueeze(0) : this;
        Tensor b = other.dim() == 1 ? other.unsqueeze(1) : other;
        Tensor product = a.tables(b);
        if (dim() == 1) {
            product = product.squeeze(-2);
        }
        if (other.dim() == 1) {
            product = product.squeeze(-1);
        }
        return product;
    }

    /** matmul for two tensors that both have at least two axes. */
    private Tensor tables(Tensor other) {
        int m = size(-2);
        int k = size(-1);
        int n = other.size(-1);
        if (k != other.size(-2)) {
            throw new IllegalArgumentException("cannot multiply " + shape + " by " + other.shape + ": the first one's "
                                               + "last size must match the second one's size before the last");
        }
        if (wide != null || other.wide != null) {
            return WideOps.matmul(this, other);
        }
        boolean forThis = requiresGrad;
        boolean forOther = other.requiresGrad;
        if (other.dim() == 2) {  // one table on the right: all the rows on the left go through it in one product
            int rows = shape.without(-1).count();  // every axis but the last counts rows
            Matrix a = new Matrix(data, rows, k);
            Matrix b = new Matrix(other.data, k, n);
            return result(a.times(b), shape.with(-1, n), new Tensor[] {this, other}, g -> {
                Matrix gm = new Matrix(g, rows, n);
                return new float[][] {forThis ? gm.times(b.transpose()) : null,
                                      forOther ? a.transpose().times(gm) : null};
            });
        }
        Shape batch = leading(shape).broadcast(leading(other.shape));
        Shape fullA = batch.then(m).then(k);
        Shape fullB = batch.then(k).then(n);
        Shape out = batch.then(m).then(n);
        float[] a = Broadcast.expand(data, shape, fullA);
        float[] b = Broadcast.expand(other.data, other.shape, fullB);
        int count = batch.count();
        float[] y = new float[out.count()];
        Threads.parallelFor(count, 1, (start, end) -> {
            for (int t = start; t < end; t++) {
                Matrix.part(a, t * m * k, m, k).timesInto(Matrix.part(b, t * k * n, k, n), y, t * m * n, false);
            }
        });
        return result(y, out, new Tensor[] {this, other}, g -> {
            float[] ga = forThis ? new float[a.length] : null;
            float[] gb = forOther ? new float[b.length] : null;
            Threads.parallelFor(count, 1, (start, end) -> {
                for (int t = start; t < end; t++) {
                    Matrix gm = Matrix.part(g, t * m * n, m, n);
                    if (forThis) {
                        gm.timesInto(Matrix.part(b, t * k * n, k, n).transpose(), ga, t * m * k, false);
                    }
                    if (forOther) {
                        Matrix.part(a, t * m * k, m, k).transpose().timesInto(gm, gb, t * k * n, false);
                    }
                }
            });
            return new float[][] {forThis ? Broadcast.reduce(ga, fullA, shape) : null,
                                  forOther ? Broadcast.reduce(gb, fullB, other.shape) : null};
        });
    }

    /** A shape without its last two axes. */
    private static Shape leading(Shape shape) {
        return Shape.of(Arrays.copyOf(shape.sizesForReading(), shape.rank() - 2));
    }

    // ----- shape

    /** The same numbers in another shape that holds as many. */
    public Tensor reshape(Shape newShape) {
        return reshape(newShape.sizesForReading());
    }

    /** The same numbers in another shape; one size may be -1 ("whatever is left"). */
    public Tensor reshape(int... newShape) {
        int[] sizes = newShape.clone();
        int unknown = -1;
        long known = 1;
        for (int i = 0; i < sizes.length; i++) {
            if (sizes[i] == -1) {
                if (unknown >= 0) {
                    throw new IllegalArgumentException("only one size can be -1 in " + Arrays.toString(newShape));
                }
                unknown = i;
            } else {
                known *= sizes[i];
            }
        }
        if (unknown >= 0) {
            if (known == 0) {
                throw new IllegalArgumentException("-1 cannot be worked out next to a size of 0 in "
                                                   + Arrays.toString(newShape));
            }
            sizes[unknown] = (int) (numel() / known);
        }
        Shape reshaped = Shape.of(sizes);
        if (reshaped.count() != numel()) {
            throw new IllegalArgumentException("cannot reshape " + shape + " into " + Arrays.toString(newShape));
        }
        if (wide != null) {
            return made(wide, dtype, reshaped, new Tensor[] {this}, g -> new double[][] {g});
        }
        return result(data, reshaped, new Tensor[] {this}, g -> new float[][] {g});
    }

    /** All axes as one: a tensor with one axis. */
    public Tensor flatten() {
        return reshape(-1);
    }

    /** The axes from {@code startDim} on as one: (8, 16, 2, 2).flatten(1) is (8, 64). */
    public Tensor flatten(int startDim) {
        if (dim() == 0) {
            axis(startDim);  // one number: only 0 and -1 are axes
            return reshape(1);
        }
        int start = shape.axis(startDim);
        int[] sizes = Arrays.copyOf(shape.sizesForReading(), start + 1);
        sizes[start] = Shape.of(Arrays.copyOfRange(shape.sizesForReading(), start, dim())).count();  // 0 if any is 0;
        // a count too big for an int is refused
        return reshape(sizes);
    }

    /** One more axis of size 1 at place {@code dim}: (3).unsqueeze(0) is (1, 3); -1 puts it at the end. */
    public Tensor unsqueeze(int dim) {
        int rank = dim();
        int at = dim < 0 ? dim + rank + 1 : dim;
        if (at < 0 || at > rank) {
            throw new IndexOutOfBoundsException("unsqueeze(" + dim + ") on the shape " + shape);
        }
        int[] sizes = new int[rank + 1];
        for (int i = 0, j = 0; i <= rank; i++) {
            sizes[i] = i == at ? 1 : size(j++);
        }
        return reshape(sizes);
    }

    /** Without the axis {@code dim} when its size is 1; unchanged otherwise, as in PyTorch. */
    public Tensor squeeze(int dim) {
        if (dim() == 0) {
            axis(dim);  // one number: 0 and -1 are allowed and change nothing
            return this;
        }
        return size(dim) == 1 ? reshape(shape.without(dim)) : this;
    }

    /** Without every axis of size 1: (1, 3, 1) becomes (3). */
    public Tensor squeeze() {
        int[] sizes = shape.sizesForReading();
        int[] kept = new int[sizes.length];
        int count = 0;
        for (int size : sizes) {
            if (size != 1) {
                kept[count++] = size;
            }
        }
        return count == sizes.length ? this : reshape(Arrays.copyOf(kept, count));
    }

    /** Swaps two axes, for example (batch, length, heads, 64) to (batch, heads, length, 64). */
    public Tensor transpose(int first, int second) {
        if (dim() == 0) {
            axis(first);  // one number: 0 and -1 are allowed and change nothing
            axis(second);
            return this;
        }
        int[] order = new int[dim()];
        for (int i = 0; i < order.length; i++) {
            order[i] = i;
        }
        order[shape.axis(first)] = shape.axis(second);
        order[shape.axis(second)] = shape.axis(first);
        return permute(order);
    }

    /**
     * Rows become columns, for a tensor with two axes (PyTorch: {@code x.t()}). A tensor with fewer axes is
     * returned as it is, and one with more is refused, as in PyTorch.
     */
    public Tensor t() {
        if (dim() > 2) {
            throw new IllegalStateException("t() takes at most two axes; this tensor has shape " + shape);
        }
        return dim() < 2 ? this : transpose(0, 1);
    }

    /** The axes in a new order: axis i of the result is axis order[i] of this tensor. */
    public Tensor permute(int... order) {
        if (order.length != dim()) {
            throw new IllegalArgumentException("permute needs " + dim() + " axes, got " + Arrays.toString(order));
        }
        int[] from = new int[order.length];
        int[] back = new int[order.length];
        int[] sizes = new int[order.length];
        Arrays.fill(back, -1);
        for (int i = 0; i < order.length; i++) {
            from[i] = shape.axis(order[i]);
            if (back[from[i]] != -1) {
                throw new IllegalArgumentException("an axis is named twice in " + Arrays.toString(order));
            }
            back[from[i]] = i;
            sizes[i] = size(from[i]);
        }
        Shape out = Shape.of(sizes);
        if (wide != null) {
            return Wide.pick(this, out, Broadcast.permuted(shape, from));
        }
        return result(Broadcast.permute(data, shape, from), out, new Tensor[] {this},
            g -> new float[][] {Broadcast.permute(g, out, back)});
    }

    /**
     * The part from {@code start} (included) to {@code end} (not included) along one axis: {@code x[:, 1:3]} in
     * PyTorch is {@code x.slice(1, 1, 3)}. The gradient of the part that was left out is 0.
     */
    public Tensor slice(int dim, int start, int end) {
        Axis axis = axisOf(shape, shape.axis(dim));
        if (start < 0 || end > axis.along || start > end) {
            throw new IndexOutOfBoundsException("slice " + start + ".." + end + " of an axis of size " + axis.along);
        }
        if (wide != null) {
            return Wide.pick(this, shape.with(axis.at, end - start), WideOps.along(axis, WideOps.range(start, end)));
        }
        int kept = end - start;
        int run = kept * axis.inner;
        float[] part = new float[axis.outer * run];
        for (int o = 0; o < axis.outer; o++) {
            System.arraycopy(data, axis.index(o, start, 0), part, o * run, run);
        }
        return result(part, shape.with(axis.at, kept), new Tensor[] {this}, g -> {
            float[] full = new float[data.length];
            for (int o = 0; o < axis.outer; o++) {
                System.arraycopy(g, o * run, full, axis.index(o, start, 0), run);
            }
            return new float[][] {full};
        });
    }

    /**
     * The entries given by number along one axis, in the order given (PyTorch: {@code x.index_select(dim, index)};
     * for the first axis, {@code x[index]} with numbers from 0 up). An entry picked twice gets both gradients.
     * A negative number is refused, as PyTorch's index_select refuses it ("index out of range").
     */
    public Tensor indexSelect(int dim, int[] index) {
        if (dim() == 0) {  // one number: the only pick is entry 0 of axis 0 or -1, and the result is that number
            axis(dim);
            if (index.length != 1 || index[0] != 0) {
                throw new IndexOutOfBoundsException("one number has only the entry 0");
            }
            return Wide.pick(this, shape, new int[] {0});  // a copy, as always here
        }
        Axis axis = axisOf(shape, shape.axis(dim));
        for (int at : index) {
            if (at < 0 || at >= axis.along) {
                throw new IndexOutOfBoundsException("index " + at + " on an axis of size " + axis.along);
            }
        }
        int[] picks = index.clone();
        if (wide != null) {
            return Wide.pick(this, shape.with(axis.at, picks.length), WideOps.along(axis, picks));
        }
        float[] picked = new float[axis.outer * picks.length * axis.inner];
        for (int o = 0; o < axis.outer; o++) {
            for (int r = 0; r < picks.length; r++) {
                System.arraycopy(data, axis.index(o, picks[r], 0), picked, (o * picks.length + r) * axis.inner,
                                 axis.inner);
            }
        }
        return result(picked, shape.with(axis.at, picks.length), new Tensor[] {this}, g -> {
            float[] full = new float[data.length];
            for (int o = 0; o < axis.outer; o++) {
                for (int r = 0; r < picks.length; r++) {
                    int to = axis.index(o, picks[r], 0);
                    int source = (o * picks.length + r) * axis.inner;
                    for (int i = 0; i < axis.inner; i++) {
                        full[to + i] += g[source + i];
                    }
                }
            }
            return new float[][] {full};
        });
    }

    /**
     * Tensors joined along one axis they already have; every other size must be the same (PyTorch: torch.cat).
     * PyTorch's old exception, that an empty tensor of shape (0) may be mixed in with any others, is not copied.
     */
    public static Tensor cat(List<Tensor> tensors, int dim) {
        if (tensors.isEmpty()) {
            throw new IllegalArgumentException("cat needs at least one tensor");
        }
        Tensor[] parts = tensors.toArray(new Tensor[0]);
        Shape first = parts[0].shape;
        int at = first.axis(dim);
        int total = 0;
        boolean anyWide = false;
        for (Tensor part : parts) {
            anyWide |= part.wide != null;
            if (part.dim() != first.rank() || !part.shape.with(at, 0).equals(first.with(at, 0))) {
                throw new IllegalArgumentException("cat along axis " + at + ": " + part.shape + " does not fit "
                                                   + first);
            }
            total += part.size(at);
        }
        Shape out = first.with(at, total);
        if (anyWide) {
            return WideOps.cat(parts, at, out);
        }
        Axis whole = axisOf(out, at);
        float[] joined = new float[out.count()];
        int offset = 0;
        int[] offsets = new int[parts.length];
        for (int p = 0; p < parts.length; p++) {
            int run = parts[p].size(at) * whole.inner;
            for (int o = 0; o < whole.outer; o++) {
                System.arraycopy(parts[p].data, o * run, joined, whole.index(o, offset, 0), run);
            }
            offsets[p] = offset;
            offset += parts[p].size(at);
        }
        return result(joined, out, parts, g -> {
            float[][] back = new float[parts.length][];
            for (int p = 0; p < parts.length; p++) {
                int run = parts[p].size(at) * whole.inner;
                back[p] = new float[parts[p].data.length];
                for (int o = 0; o < whole.outer; o++) {
                    System.arraycopy(g, whole.index(o, offsets[p], 0), back[p], o * run, run);
                }
            }
            return back;
        });
    }

    // ----- adding up

    /** The sum of every number, as one number. */
    public Tensor sum() {
        if (wide != null) {
            return WideOps.sum(this);
        }
        double total = 0;
        for (int at = 0; at < data.length; at += SUM_PIECE) {  // piece by piece, so that long sums stay exact
            total += Rows.sum(data, at, Math.min(SUM_PIECE, data.length - at));
        }
        return result(new float[] {(float) total}, Shape.of(), new Tensor[] {this}, g -> {
            float[] back = new float[data.length];
            Arrays.fill(back, g[0]);
            return new float[][] {back};
        });
    }

    /** The sums along one axis (-1 is the last); keepDim keeps that axis with size 1. */
    public Tensor sum(int dim, boolean keepDim) {
        Axis axis = axis(dim);
        if (wide != null) {
            return WideOps.sum(this, axis, keepDim);
        }
        float[] sums = new float[axis.outer * axis.inner];
        for (int o = 0; o < axis.outer; o++) {
            for (int i = 0; i < axis.inner; i++) {
                double total = 0;
                for (int k = 0; k < axis.along; k++) {
                    total += data[axis.index(o, k, i)];
                }
                sums[o * axis.inner + i] = (float) total;
            }
        }
        return result(sums, reduced(axis, keepDim), new Tensor[] {this}, g -> {
            float[] back = new float[data.length];
            for (int o = 0; o < axis.outer; o++) {
                for (int k = 0; k < axis.along; k++) {
                    System.arraycopy(g, o * axis.inner, back, axis.index(o, k, 0), axis.inner);
                }
            }
            return new float[][] {back};
        });
    }

    /** The sums along one axis, which is then gone (PyTorch: {@code x.sum(dim)}). */
    public Tensor sum(int dim) {
        return sum(dim, false);
    }

    /** The mean of every number. */
    public Tensor mean() {
        floatsOnly("mean");
        return sum().div((double) numel());
    }

    /** The means along one axis. */
    public Tensor mean(int dim, boolean keepDim) {
        floatsOnly("mean");
        return sum(dim, keepDim).div((double) axis(dim).along);
    }

    /** Refuses whole numbers and true/false where PyTorch refuses them. */
    private void floatsOnly(String operation) {
        if (!dtype.isFloatingPoint()) {
            throw new IllegalStateException(operation + " needs floating-point numbers, as in PyTorch; this tensor "
                                            + "is " + dtype + ": use to(DType.FLOAT32) first");
        }
    }

    public Tensor mean(int dim) {
        return mean(dim, false);
    }

    // ----- the biggest number

    /**
     * The biggest of all the numbers, as one number. When several numbers tie, each gets an equal share of the
     * gradient, as in PyTorch. If any number is a NaN, the result is a NaN.
     */
    public Tensor max() {
        if (wide != null) {
            return WideOps.max(this);
        }
        if (data.length == 0) {
            throw new IllegalStateException("max() of a tensor with no numbers");
        }
        final float top = data[argmax()];
        return result(new float[] {top}, Shape.of(), new Tensor[] {this}, g -> {
            int ties = 0;
            for (float value : data) {
                if (isTop(value, top)) {
                    ties++;
                }
            }
            float[] back = new float[data.length];
            for (int i = 0; i < back.length; i++) {
                back[i] = isTop(data[i], top) ? g[0] / ties : 0f;
            }
            return new float[][] {back};
        });
    }

    /** Whether a number is the biggest one: equal to it, or a NaN when the biggest is a NaN. */
    private static boolean isTop(float value, float top) {
        return value == top || (Float.isNaN(top) && Float.isNaN(value));
    }

    /** The biggest number along one axis, which is then gone. */
    public Tensor max(int dim) {
        return max(dim, false);
    }

    /**
     * The biggest number along one axis (PyTorch: {@code x.max(dim).values}; PyTorch's max(dim) gives the values
     * and the places together, here the places come from {@link #argmax(int)}). The gradient goes to the place that
     * {@link #argmax(int)} names: the first one on a tie.
     */
    public Tensor max(int dim, boolean keepDim) {
        Axis axis = axis(dim);
        if (wide != null) {
            return WideOps.max(this, axis, keepDim);
        }
        int[] places = places(axis);
        float[] best = new float[places.length];
        for (int o = 0; o < axis.outer; o++) {
            for (int i = 0; i < axis.inner; i++) {
                best[o * axis.inner + i] = data[axis.index(o, places[o * axis.inner + i], i)];
            }
        }
        return result(best, reduced(axis, keepDim), new Tensor[] {this}, g -> {
            float[] back = new float[data.length];
            for (int o = 0; o < axis.outer; o++) {
                for (int i = 0; i < axis.inner; i++) {
                    back[axis.index(o, places[o * axis.inner + i], i)] = g[o * axis.inner + i];
                }
            }
            return new float[][] {back};
        });
    }

    /**
     * Along one axis, the place of the biggest number: the first one on a tie; a NaN counts as the biggest, as in
     * PyTorch. The result is listed row after row, in the shape this tensor has without that axis: for scores of
     * shape (batch, classes), {@code argmax(-1)} is the best class of each row.
     */
    public int[] argmax(int dim) {
        return places(axis(dim));
    }

    /** The place of the biggest of all the numbers, counting row after row from 0; the first one on a tie. */
    public int argmax() {
        return places(new Axis(0, 1, numel(), 1))[0];
    }

    private int[] places(Axis axis) {
        if (wide != null) {
            return WideOps.places(wide, axis);
        }
        if (axis.along == 0) {
            throw new IllegalStateException("the biggest number along an axis of size 0");
        }
        int[] places = new int[axis.outer * axis.inner];
        for (int o = 0; o < axis.outer; o++) {
            for (int i = 0; i < axis.inner; i++) {
                int at = 0;
                for (int k = 1; k < axis.along && !Float.isNaN(data[axis.index(o, at, i)]); k++) {
                    float value = data[axis.index(o, k, i)];
                    if (value > data[axis.index(o, at, i)] || Float.isNaN(value)) {
                        at = k;
                    }
                }
                places[o * axis.inner + i] = at;
            }
        }
        return places;
    }

    // ----- scores to probabilities

    /**
     * Along one axis, numbers from 0 to 1 that add up to 1: e^x divided by the sum of e^x. The biggest number is
     * taken off first, so that e^x cannot overflow; in exact math the result is the same. (A number far below the
     * biggest rounds to 0; plus infinity, or minus infinity everywhere, gives NaN, as in PyTorch.)
     */
    public Tensor softmax(int dim) {
        Axis axis = axis(dim);
        if (wide != null) {
            return WideOps.softmax(this, axis);
        }
        float[] y = new float[data.length];
        int n = axis.along;
        boolean rows = axis.inner == 1;  // the last axis: each line is a row of numbers next to each other
        lines(axis, (o, i) -> {
            if (rows) {
                int at = o * n;
                Rows.expScaled(data, at, n, Rows.max(data, at, n), 1f, y, at);
                float share = (float) (1.0 / Rows.sum(y, at, n));
                for (int k = at; k < at + n; k++) {
                    y[k] *= share;
                }
                return;
            }
            float top = top(axis, o, i);
            double total = 0;
            for (int k = 0; k < axis.along; k++) {
                total += Math.exp(data[axis.index(o, k, i)] - top);
            }
            for (int k = 0; k < axis.along; k++) {
                y[axis.index(o, k, i)] = (float) (Math.exp(data[axis.index(o, k, i)] - top) / total);
            }
        });
        return result(y, shape, new Tensor[] {this}, g -> {
            float[] back = new float[g.length];
            lines(axis, (o, i) -> {
                if (rows) {
                    int at = o * n;
                    float dot = (float) Rows.dot(g, at, y, at, n);
                    for (int k = at; k < at + n; k++) {
                        back[k] = y[k] * (g[k] - dot);
                    }
                    return;
                }
                double dot = 0;
                for (int k = 0; k < axis.along; k++) {
                    dot += (double) g[axis.index(o, k, i)] * y[axis.index(o, k, i)];
                }
                for (int k = 0; k < axis.along; k++) {
                    int at = axis.index(o, k, i);
                    back[at] = (float) (y[at] * (g[at] - dot));
                }
            });
            return new float[][] {back};
        });
    }

    /** The logarithm of {@link #softmax}, worked out directly: exact even where softmax would round to 0. */
    public Tensor logSoftmax(int dim) {
        Axis axis = axis(dim);
        if (wide != null) {
            return WideOps.logSoftmax(this, axis);
        }
        float[] y = new float[data.length];
        int n = axis.along;
        boolean rows = axis.inner == 1;
        lines(axis, (o, i) -> {
            if (rows) {
                int at = o * n;
                float top = Rows.max(data, at, n);
                double logTotal = Rows.logSumExp(data, at, n, top);
                for (int k = at; k < at + n; k++) {
                    y[k] = (float) (data[k] - top - logTotal);
                }
                return;
            }
            float top = top(axis, o, i);
            double total = 0;
            for (int k = 0; k < axis.along; k++) {
                total += Math.exp(data[axis.index(o, k, i)] - top);
            }
            double logTotal = Math.log(total);
            for (int k = 0; k < axis.along; k++) {
                y[axis.index(o, k, i)] = (float) (data[axis.index(o, k, i)] - top - logTotal);
            }
        });
        return result(y, shape, new Tensor[] {this}, g -> {
            float[] back = new float[g.length];
            lines(axis, (o, i) -> {
                if (rows) {
                    int at = o * n;
                    Rows.expScaled(y, at, n, 0f, (float) Rows.sum(g, at, n), back, at);  // y is never above 0
                    for (int k = at; k < at + n; k++) {
                        back[k] = g[k] - back[k];
                    }
                    return;
                }
                double total = 0;
                for (int k = 0; k < axis.along; k++) {
                    total += g[axis.index(o, k, i)];
                }
                for (int k = 0; k < axis.along; k++) {
                    int at = axis.index(o, k, i);
                    back[at] = (float) (g[at] - Math.exp(y[at]) * total);
                }
            });
            return new float[][] {back};
        });
    }

    /** One line of numbers along an axis: block o, place i inside it. */
    private interface Line {
        void at(int o, int i);
    }

    /**
     * Runs body for every line along the axis, on all threads. Each line is worked out on its own and written to its
     * own numbers, so the result does not depend on the number of threads.
     */
    private static void lines(Axis axis, Line body) {
        Threads.parallelFor(axis.outer * axis.inner, Math.max(1, Threads.PIECE / Math.max(1, axis.along)),
            (start, end) -> {
                for (int line = start; line < end; line++) {
                    body.at(line / axis.inner, line % axis.inner);
                }
            });
    }

    private float top(Axis axis, int o, int i) {
        float top = Float.NEGATIVE_INFINITY;
        for (int k = 0; k < axis.along; k++) {
            top = Math.max(top, data[axis.index(o, k, i)]);
        }
        return top;
    }

    // ----- more math, number by number (MathOps); these run the plain loops for every kind, FLOAT32 too

    /** The logarithm to the base 2. */
    public Tensor log2() {
        return MathOps.log2(this);
    }

    /** The logarithm to the base 10. */
    public Tensor log10() {
        return MathOps.log10(this);
    }

    /** log(1 + x), exact for a small x. */
    public Tensor log1p() {
        return MathOps.log1p(this);
    }

    /** e^x - 1, exact for a small x. */
    public Tensor expm1() {
        return MathOps.expm1(this);
    }

    /** 2 to the power x. */
    public Tensor exp2() {
        return MathOps.exp2(this);
    }

    public Tensor sin() {
        return MathOps.sin(this);
    }

    public Tensor cos() {
        return MathOps.cos(this);
    }

    public Tensor tan() {
        return MathOps.tan(this);
    }

    public Tensor asin() {
        return MathOps.asin(this);
    }

    public Tensor acos() {
        return MathOps.acos(this);
    }

    public Tensor atan() {
        return MathOps.atan(this);
    }

    public Tensor sinh() {
        return MathOps.sinh(this);
    }

    public Tensor cosh() {
        return MathOps.cosh(this);
    }

    /** The inverse of sinh. */
    public Tensor asinh() {
        return MathOps.asinh(this);
    }

    /** The inverse of cosh, for x of 1 or more. */
    public Tensor acosh() {
        return MathOps.acosh(this);
    }

    /** The inverse of tanh, for x between -1 and 1. */
    public Tensor atanh() {
        return MathOps.atanh(this);
    }

    /** 1 / sqrt(x). */
    public Tensor rsqrt() {
        return MathOps.rsqrt(this);
    }

    /** 1 / x. */
    public Tensor reciprocal() {
        return MathOps.reciprocal(this);
    }

    /** The error function, 2 / sqrt(pi) times the integral of e^(-t^2) from 0 to x: what an exact GELU needs. */
    public Tensor erf() {
        return MathOps.erf(this);
    }

    /** 1 - erf(x), exact where it is tiny. */
    public Tensor erfc() {
        return MathOps.erfc(this);
    }

    /** x times x; whole numbers stay whole. */
    public Tensor square() {
        return MathOps.square(this);
    }

    /** Rounded down to a whole number. The gradient is 0, as in PyTorch. */
    public Tensor floor() {
        return MathOps.step(this, "floor", Math::floor);
    }

    /** Rounded up to a whole number. */
    public Tensor ceil() {
        return MathOps.step(this, "ceil", Math::ceil);
    }

    /** Rounded to the nearest whole number; a half goes to the even one (2.5 to 2), as in PyTorch. */
    public Tensor round() {
        return MathOps.step(this, "round", Math::rint);
    }

    /** The whole part: rounded toward 0. */
    public Tensor trunc() {
        return MathOps.step(this, "trunc", MathOps::trunc);
    }

    /** The part after the point, with the sign of x: frac(-2.5) is -0.5. */
    public Tensor frac() {
        return MathOps.frac(this);
    }

    /** -1, 0 or 1 by the sign of each number; a NaN gives 0. The gradient is 0. */
    public Tensor sign() {
        return MathOps.sign(this);
    }

    /** NaN becomes 0, and the infinities the biggest and smallest numbers of the kind (PyTorch: nan_to_num). */
    public Tensor nanToNum() {
        return MathOps.nanToNum(this, 0.0, MathOps.biggest(dtype), -MathOps.biggest(dtype));
    }

    public Tensor nanToNum(double nan, double posinf, double neginf) {
        return MathOps.nanToNum(this, nan, posinf, neginf);
    }

    /**
     * Every number brought into min..max (PyTorch: {@code x.clamp(min, max)}). The gradient is 1 strictly inside
     * and 0 outside and on the two bounds, as in PyTorch 2.15. Whole numbers become FLOAT32 here, and stay whole
     * with {@link #clamp(long, long)}.
     */
    public Tensor clamp(double min, double max) {
        return MathOps.clamp(this, min, max, false);
    }

    public Tensor clamp(long min, long max) {
        return MathOps.clamp(this, min, max, true);
    }

    /** Every number at least min (PyTorch: {@code x.clamp(min=...)}, {@code x.clamp_min}). */
    public Tensor clampMin(double min) {
        return MathOps.clampMin(this, min, false);
    }

    public Tensor clampMin(long min) {
        return MathOps.clampMin(this, min, true);
    }

    /** Every number at most max (PyTorch: {@code x.clamp(max=...)}, {@code x.clamp_max}). */
    public Tensor clampMax(double max) {
        return MathOps.clampMax(this, max, false);
    }

    public Tensor clampMax(long max) {
        return MathOps.clampMax(this, max, true);
    }

    /** This tensor to the power of another, number by number, with broadcasting (PyTorch: {@code a ** b}). */
    public Tensor pow(Tensor exponent) {
        return MathOps.pow(this, exponent);
    }

    /** The bigger of each pair, with broadcasting; where the two are equal, each gets half the gradient. */
    public Tensor maximum(Tensor other) {
        return MathOps.maximum(this, other);
    }

    public Tensor minimum(Tensor other) {
        return MathOps.minimum(this, other);
    }

    /** The angle of the point (x, y), where this tensor is y (PyTorch: {@code torch.atan2(y, x)}). */
    public Tensor atan2(Tensor x) {
        return MathOps.atan2(this, x);
    }

    /** sqrt(a * a + b * b) without overflow. */
    public Tensor hypot(Tensor other) {
        return MathOps.hypot(this, other);
    }

    /** The rest of the division, with the sign of this tensor, as Java's % (PyTorch: {@code torch.fmod}). */
    public Tensor fmod(Tensor other) {
        return MathOps.fmod(this, other);
    }

    /** The rest of the division, with the sign of the other tensor, as Python's % (PyTorch: {@code a % b}). */
    public Tensor remainder(Tensor other) {
        return MathOps.remainder(this, other);
    }

    /** The division rounded down (PyTorch: {@code a // b}). */
    public Tensor floorDivide(Tensor other) {
        return MathOps.floorDivide(this, other);
    }

    /** this + weight * (end - this) (PyTorch: {@code torch.lerp(start, end, weight)}). */
    public Tensor lerp(Tensor end, Tensor weight) {
        return MathOps.lerp(this, end, weight);
    }

    public Tensor lerp(Tensor end, double weight) {
        return MathOps.lerp(this, end, Torch.scalar(weight, dtype));
    }

    // ----- comparisons: a true/false tensor (BOOL), with broadcasting; the other side is a tensor or a number

    /** Where this == other (PyTorch: {@code a == b}). */
    public Tensor eq(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag(a == b));
    }

    public Tensor eq(double number) {
        return MathOps.compare(this, number, (a, b) -> MathOps.flag(a == b));
    }

    /** Where this != other (PyTorch: {@code a != b}). */
    public Tensor ne(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag(a != b));
    }

    public Tensor ne(double number) {
        return MathOps.compare(this, number, (a, b) -> MathOps.flag(a != b));
    }

    /** Where this < other (PyTorch: {@code a < b}). */
    public Tensor lt(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag(a < b));
    }

    public Tensor lt(double number) {
        return MathOps.compare(this, number, (a, b) -> MathOps.flag(a < b));
    }

    /** Where this <= other (PyTorch: {@code a <= b}). */
    public Tensor le(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag(a <= b));
    }

    public Tensor le(double number) {
        return MathOps.compare(this, number, (a, b) -> MathOps.flag(a <= b));
    }

    /** Where this > other (PyTorch: {@code a > b}). */
    public Tensor gt(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag(a > b));
    }

    public Tensor gt(double number) {
        return MathOps.compare(this, number, (a, b) -> MathOps.flag(a > b));
    }

    /** Where this >= other (PyTorch: {@code a >= b}). */
    public Tensor ge(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag(a >= b));
    }

    public Tensor ge(double number) {
        return MathOps.compare(this, number, (a, b) -> MathOps.flag(a >= b));
    }

    /** Where both are true; any number but 0 counts as true (PyTorch: {@code torch.logical_and}). */
    public Tensor logicalAnd(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag(a != 0 && b != 0));
    }

    public Tensor logicalOr(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag(a != 0 || b != 0));
    }

    public Tensor logicalXor(Tensor other) {
        return MathOps.compare(this, other, (a, b) -> MathOps.flag((a != 0) != (b != 0)));
    }

    /** True where the number is 0 or false (PyTorch: {@code ~mask}, {@code torch.logical_not}). */
    public Tensor logicalNot() {
        return MathOps.compare(this, 0.0, (a, b) -> MathOps.flag(a == 0));
    }

    public Tensor isnan() {
        return MathOps.compare(this, 0.0, (a, b) -> MathOps.flag(Double.isNaN(a)));
    }

    public Tensor isinf() {
        return MathOps.compare(this, 0.0, (a, b) -> MathOps.flag(Double.isInfinite(a)));
    }

    public Tensor isfinite() {
        return MathOps.compare(this, 0.0, (a, b) -> MathOps.flag(Double.isFinite(a)));
    }

    /** Where the two are close: |a - b| at most 0.00000001 + 0.00001 * |b| (PyTorch: {@code torch.isclose}). */
    public Tensor isclose(Tensor other) {
        return MathOps.isclose(this, other, 1e-5, 1e-8, false);
    }

    public Tensor isclose(Tensor other, double rtol, double atol, boolean equalNan) {
        return MathOps.isclose(this, other, rtol, atol, equalNan);
    }

    /** Whether every pair is close (PyTorch: {@code torch.allclose(a, b)}). */
    public boolean allclose(Tensor other) {
        return MathOps.allclose(this, other, 1e-5, 1e-8, false);
    }

    public boolean allclose(Tensor other, double rtol, double atol, boolean equalNan) {
        return MathOps.allclose(this, other, rtol, atol, equalNan);
    }

    /** Whether the other tensor has the same shape and the same numbers (PyTorch: {@code torch.equal(a, b)}). */
    public boolean equal(Tensor other) {
        return MathOps.equal(this, other);
    }

    /**
     * This tensor where the condition is true, the other one where it is false, all three broadcast together
     * (PyTorch: {@code x.where(condition, other)}, {@code torch.where(condition, x, other)}).
     */
    public Tensor where(Tensor condition, Tensor other) {
        return MathOps.where(condition, this, other);
    }

    /** {@link #where(Tensor, Tensor)} with a plain number, taken as a floating-point number as a Java double is. */
    public Tensor where(Tensor condition, double other) {
        return MathOps.where(condition, this, MathOps.numberFor(this, other));
    }

    /** The value where the mask is true, this tensor elsewhere; the kind stays (PyTorch: x.masked_fill(mask, v)). */
    public Tensor maskedFill(Tensor mask, double value) {
        return MathOps.maskedFill(this, mask, value);
    }

    // ----- moving, repeating, picking and placing (ShapeOps); the results are copies, the kind stays

    /** A copy of the numbers that the gradient flows through (PyTorch: {@code x.clone()}). */
    @Override
    public Tensor clone() {
        return Wide.pick(this, shape, WideOps.range(0, numel()));
    }

    /** {@link #reshape(int...)}: here it always shares the numbers, so it is PyTorch's view and reshape at once. */
    public Tensor view(int... newShape) {
        return reshape(newShape);
    }

    /** Repeated to fill a bigger shape; -1 keeps an axis (PyTorch: {@code x.expand(sizes)}). */
    public Tensor expand(int... sizes) {
        return ShapeOps.expand(this, sizes);
    }

    public Tensor expandAs(Tensor other) {
        return ShapeOps.expand(this, other.shape().sizesForReading().clone());
    }

    public Tensor broadcastTo(int... sizes) {
        return ShapeOps.expand(this, sizes);
    }

    /** The whole tensor repeated {@code times[d]} times along axis d (PyTorch: {@code x.repeat}). */
    public Tensor repeat(int... times) {
        return ShapeOps.repeat(this, times);
    }

    public Tensor tile(int... times) {
        return ShapeOps.tile(this, times);
    }

    public Tensor repeatInterleave(int times, int dim) {
        return ShapeOps.repeatInterleave(this, times, dim);
    }

    /** Axes startDim to endDim (both included) made one. */
    public Tensor flatten(int startDim, int endDim) {
        return ShapeOps.flatten(this, startDim, endDim);
    }

    public Tensor unflatten(int dim, int... sizes) {
        return ShapeOps.unflatten(this, dim, sizes);
    }

    public Tensor movedim(int source, int destination) {
        return ShapeOps.movedim(this, source, destination);
    }

    public Tensor swapaxes(int first, int second) {
        return transpose(first, second);
    }

    public Tensor flip(int... dims) {
        return ShapeOps.flip(this, dims);
    }

    public Tensor roll(int shift, int dim) {
        return ShapeOps.roll(this, new int[] {shift}, new int[] {dim});
    }

    /** The numbers shifted along several axes; with no axes, as one row (PyTorch: {@code torch.roll}). */
    public Tensor roll(int[] shifts, int... dims) {
        return ShapeOps.roll(this, shifts, dims);
    }

    /** Python's {@code x[start:end:step]} along one axis: negative places count from the end; out of range is cut. */
    public Tensor slice(int dim, int start, int end, int step) {
        return ShapeOps.slice(this, dim, start, end, step);
    }

    public Tensor narrow(int dim, int start, int length) {
        return ShapeOps.narrow(this, dim, start, length);
    }

    /** One place along an axis, without that axis (PyTorch: {@code x[i]}, {@code x.select(dim, i)}). */
    public Tensor select(int dim, int index) {
        return ShapeOps.select(this, dim, index);
    }

    public List<Tensor> split(int size, int dim) {
        return ShapeOps.split(this, size, dim);
    }

    public List<Tensor> split(int[] sizes, int dim) {
        return ShapeOps.split(this, sizes, dim);
    }

    public List<Tensor> chunk(int chunks, int dim) {
        return ShapeOps.chunk(this, chunks, dim);
    }

    public List<Tensor> unbind(int dim) {
        return ShapeOps.unbind(this, dim);
    }

    /** {@link #indexSelect(int, int[])} with an INT64 tensor as the index. */
    public Tensor indexSelect(int dim, Tensor index) {
        return ShapeOps.indexSelect(this, dim, index);
    }

    /** For dim 0: out[i][j] = x[index[i][j]][j] (PyTorch: {@code torch.gather}); the index is INT64. */
    public Tensor gather(int dim, Tensor index) {
        return ShapeOps.gather(this, dim, index);
    }

    /** A copy with src placed where the index says; for dim 0: out[index[i][j]][j] = src[i][j]. */
    public Tensor scatter(int dim, Tensor index, Tensor src) {
        return ShapeOps.scatter(this, dim, index, src, false);
    }

    public Tensor scatter(int dim, Tensor index, double value) {
        return ShapeOps.scatter(this, dim, index, value);
    }

    /** {@link #scatter(int, Tensor, Tensor)} adding instead of replacing (PyTorch: {@code x.scatter_add}). */
    public Tensor scatterAdd(int dim, Tensor index, Tensor src) {
        return ShapeOps.scatter(this, dim, index, src, true);
    }

    /** The numbers where the BOOL mask is true, as one axis (PyTorch: {@code x[mask]}). */
    public Tensor maskedSelect(Tensor mask) {
        return ShapeOps.maskedSelect(this, mask);
    }

    /** The places of the numbers that are not 0: an INT64 table of one row per number and one column per axis. */
    public Tensor nonzero() {
        return ShapeOps.nonzero(this);
    }

    public Tensor tril() {
        return ShapeOps.triangle(this, 0, true);
    }

    public Tensor tril(int diagonal) {
        return ShapeOps.triangle(this, diagonal, true);
    }

    public Tensor triu() {
        return ShapeOps.triangle(this, 0, false);
    }

    public Tensor triu(int diagonal) {
        return ShapeOps.triangle(this, diagonal, false);
    }

    public Tensor diagonal(int offset, int dim1, int dim2) {
        return ShapeOps.diagonal(this, offset, dim1, dim2);
    }

    /** PyTorch's {@code torch.diag}: a square table from one axis, or the diagonal of a table. */
    public Tensor diag(int diagonal) {
        return ShapeOps.diag(this, diagonal);
    }

    // ----- reductions over several axes, running sums, sorting (Reductions)

    /** The sums over several axes; no axis named means all of them (PyTorch: {@code x.sum(dims, keepdim)}). */
    public Tensor sum(int[] dims, boolean keepDim) {
        return Reductions.sum(this, dims, keepDim);
    }

    public Tensor mean(int[] dims, boolean keepDim) {
        return Reductions.mean(this, dims, keepDim);
    }

    /** The spread of all the numbers, with Bessel's correction (n - 1), as PyTorch's default. */
    public Tensor var() {
        return Reductions.var(this, new int[0], 1.0, false);
    }

    public Tensor var(int dim) {
        return Reductions.var(this, new int[] {dim}, 1.0, false);
    }

    /** The sum of (x - mean)^2 over the axes, divided by (n - correction) (PyTorch: {@code x.var(dims, correction=)}). */
    public Tensor var(int[] dims, double correction, boolean keepDim) {
        return Reductions.var(this, dims, correction, keepDim);
    }

    public Tensor std() {
        return Reductions.std(this, new int[0], 1.0, false);
    }

    public Tensor std(int dim) {
        return Reductions.std(this, new int[] {dim}, 1.0, false);
    }

    public Tensor std(int[] dims, double correction, boolean keepDim) {
        return Reductions.std(this, dims, correction, keepDim);
    }

    public Tensor prod() {
        return Reductions.prod(this, new int[0], false);
    }

    public Tensor prod(int dim, boolean keepDim) {
        return Reductions.prod(this, new int[] {dim}, keepDim);
    }

    public Tensor logsumexp(int dim, boolean keepDim) {
        return Reductions.logsumexp(this, new int[] {dim}, keepDim);
    }

    public Tensor logsumexp(int[] dims, boolean keepDim) {
        return Reductions.logsumexp(this, dims, keepDim);
    }

    /** The 2-norm of all the numbers (PyTorch: {@code torch.linalg.vector_norm(x)}, {@code x.norm()}). */
    public Tensor norm() {
        return Reductions.norm(this, 2.0, new int[0], false);
    }

    public Tensor norm(double p) {
        return Reductions.norm(this, p, new int[0], false);
    }

    /** The p-norm over the axes; p may be infinite or 0 (PyTorch: {@code torch.linalg.vector_norm}). */
    public Tensor norm(double p, int[] dims, boolean keepDim) {
        return Reductions.norm(this, p, dims, keepDim);
    }

    /** Whether every number is not 0: a BOOL tensor of one number. */
    public Tensor all() {
        return Reductions.all(this, new int[0], false, true);
    }

    public Tensor all(int dim, boolean keepDim) {
        return Reductions.all(this, new int[] {dim}, keepDim, true);
    }

    public Tensor any() {
        return Reductions.all(this, new int[0], false, false);
    }

    public Tensor any(int dim, boolean keepDim) {
        return Reductions.all(this, new int[] {dim}, keepDim, false);
    }

    public Tensor countNonzero(int... dims) {
        return Reductions.countNonzero(this, dims);
    }

    /** The biggest number over the axes; ties share the gradient (PyTorch: {@code x.amax(dims, keepdim)}). */
    public Tensor amax(int[] dims, boolean keepDim) {
        return Reductions.amax(this, dims, keepDim, true);
    }

    public Tensor amin(int[] dims, boolean keepDim) {
        return Reductions.amax(this, dims, keepDim, false);
    }

    /** The smallest of all the numbers; a NaN wins; ties share the gradient. */
    public Tensor min() {
        return Reductions.amax(this, new int[0], false, false);
    }

    /** The smallest numbers along an axis, values only, as {@link #max(int)}; the places: {@link #minWithIndices}. */
    public Tensor min(int dim) {
        return min(dim, false);
    }

    public Tensor min(int dim, boolean keepDim) {
        return Reductions.best(this, dim, keepDim, false).values();
    }

    /** The biggest number along an axis and its place (PyTorch: {@code values, indices = x.max(dim, keepdim)}). */
    public ValuesIndices maxWithIndices(int dim, boolean keepDim) {
        return Reductions.best(this, dim, keepDim, true);
    }

    public ValuesIndices minWithIndices(int dim, boolean keepDim) {
        return Reductions.best(this, dim, keepDim, false);
    }

    /** The places of the biggest numbers along an axis, as an INT64 tensor (PyTorch: {@code x.argmax(dim, keepdim)}). */
    public Tensor argmax(int dim, boolean keepDim) {
        return Reductions.argBest(this, new int[] {dim}, keepDim, true);
    }

    /** The place of the smallest of all the numbers, counting row after row from 0; the first one on a tie. */
    public int argmin() {
        return (int) Reductions.argBest(this, new int[0], false, false).itemDouble();
    }

    public int[] argmin(int dim) {
        return argmin(dim, false).toIntArray();
    }

    public Tensor argmin(int dim, boolean keepDim) {
        return Reductions.argBest(this, new int[] {dim}, keepDim, false);
    }

    public Tensor cumsum(int dim) {
        return Reductions.cumsum(this, dim);
    }

    public Tensor cumprod(int dim) {
        return Reductions.cumprod(this, dim);
    }

    /** Each row along an axis in order, and where each number came from; a NaN counts as the biggest. */
    public ValuesIndices sort(int dim, boolean descending) {
        return Reductions.sort(this, dim, descending);
    }

    public ValuesIndices sort() {
        return Reductions.sort(this, -1, false);
    }

    public Tensor argsort(int dim, boolean descending) {
        return Reductions.sort(this, dim, descending).indices();
    }

    /** The k biggest (or smallest) numbers along an axis, biggest first (smallest first), and their places. */
    public ValuesIndices topk(int k, int dim, boolean largest) {
        return Reductions.topk(this, k, dim, largest);
    }

    public ValuesIndices topk(int k) {
        return Reductions.topk(this, k, -1, true);
    }

    // ----- the strict matrix products (Products); matmul does the work

    /** Two tables, no broadcasting (PyTorch: {@code torch.mm}). */
    public Tensor mm(Tensor other) {
        return Products.mm(this, other);
    }

    /** Two stacks of tables of one count (PyTorch: {@code torch.bmm}). */
    public Tensor bmm(Tensor other) {
        return Products.bmm(this, other);
    }

    public Tensor mv(Tensor vector) {
        return Products.mv(this, vector);
    }

    public Tensor dot(Tensor other) {
        return Products.dot(this, other);
    }

    public Tensor outer(Tensor other) {
        return Products.outer(this, other);
    }

    public Tensor trace() {
        return Products.trace(this);
    }

    // ----- in place (InPlace): the tensor's own numbers change, and so does every tensor sharing them

    public Tensor add_(Tensor other) {
        return InPlace.apply(this, "add_", t -> t.add(other), other);
    }

    public Tensor add_(double number) {
        return InPlace.apply(this, "add_", t -> t.add(number));
    }

    /** A whole number: whole-number tensors stay whole, as {@link #add(long)}. */
    public Tensor add_(long number) {
        return InPlace.apply(this, "add_", t -> t.add(number));
    }

    public Tensor sub_(long number) {
        return InPlace.apply(this, "sub_", t -> t.sub(number));
    }

    public Tensor mul_(long number) {
        return InPlace.apply(this, "mul_", t -> t.mul(number));
    }

    public Tensor sub_(Tensor other) {
        return InPlace.apply(this, "sub_", t -> t.sub(other), other);
    }

    public Tensor sub_(double number) {
        return InPlace.apply(this, "sub_", t -> t.sub(number));
    }

    public Tensor mul_(Tensor other) {
        return InPlace.apply(this, "mul_", t -> t.mul(other), other);
    }

    public Tensor mul_(double number) {
        return InPlace.apply(this, "mul_", t -> t.mul(number));
    }

    public Tensor div_(Tensor other) {
        return InPlace.apply(this, "div_", t -> t.div(other), other);
    }

    public Tensor div_(double number) {
        return InPlace.apply(this, "div_", t -> t.div(number));
    }

    public Tensor pow_(double power) {
        return InPlace.apply(this, "pow_", t -> t.pow(power));
    }

    public Tensor neg_() {
        return InPlace.apply(this, "neg_", Tensor::neg);
    }

    public Tensor abs_() {
        return InPlace.apply(this, "abs_", Tensor::abs);
    }

    public Tensor exp_() {
        return InPlace.apply(this, "exp_", Tensor::exp);
    }

    public Tensor log_() {
        return InPlace.apply(this, "log_", Tensor::log);
    }

    public Tensor sqrt_() {
        return InPlace.apply(this, "sqrt_", Tensor::sqrt);
    }

    public Tensor relu_() {
        return InPlace.apply(this, "relu_", Tensor::relu);
    }

    public Tensor sigmoid_() {
        return InPlace.apply(this, "sigmoid_", Tensor::sigmoid);
    }

    public Tensor tanh_() {
        return InPlace.apply(this, "tanh_", Tensor::tanh);
    }

    public Tensor clamp_(double min, double max) {
        return InPlace.apply(this, "clamp_", t -> t.clamp(min, max));
    }

    public Tensor clamp_(long min, long max) {
        return InPlace.apply(this, "clamp_", t -> t.clamp(min, max));
    }

    public Tensor maskedFill_(Tensor mask, double value) {
        return InPlace.apply(this, "maskedFill_", t -> t.maskedFill(mask, value));
    }

    // ----- placing numbers into a part (Placing): Python's x[a:b] = v

    /** A copy with src in {@code x[start:end:step]} along an axis; src broadcasts (PyTorch: torch.slice_scatter). */
    public Tensor sliceScatter(Tensor src, int dim, int start, int end, int step) {
        return Placing.sliceScatter(this, src, dim, start, end, step);
    }

    /** A copy with src at one place of an axis (PyTorch: {@code torch.select_scatter}, Python's {@code x[i] = v}). */
    public Tensor selectScatter(Tensor src, int dim, int index) {
        return Placing.selectScatter(this, src, dim, index);
    }

    /** A copy with the rows {@code index} (INT64) of an axis replaced by source's (PyTorch: {@code x.index_copy}). */
    public Tensor indexCopy(int dim, Tensor index, Tensor source) {
        return Placing.indexCopy(this, dim, index, source, false);
    }

    /** A copy with source added to the rows {@code index} of an axis; a row named twice gets both. */
    public Tensor indexAdd(int dim, Tensor index, Tensor source) {
        return Placing.indexCopy(this, dim, index, source, true);
    }

    public Tensor indexFill(int dim, Tensor index, double value) {
        return Placing.indexFill(this, dim, index, value);
    }

    public Tensor indexCopy_(int dim, Tensor index, Tensor source) {
        return InPlace.apply(this, "indexCopy_", t -> t.indexCopy(dim, index, source), source);
    }

    public Tensor indexAdd_(int dim, Tensor index, Tensor source) {
        return InPlace.apply(this, "indexAdd_", t -> t.indexAdd(dim, index, source), source);
    }

    public Tensor indexFill_(int dim, Tensor index, double value) {
        return InPlace.apply(this, "indexFill_", t -> t.indexFill(dim, index, value));
    }

    /** Every number {@code value} (PyTorch: {@code x.fill_(value)}). */
    public Tensor fill_(double value) {
        return InPlace.fill(this, value);
    }

    public Tensor zero_() {
        return InPlace.fill(this, 0.0);
    }

    /** The numbers of src, broadcast to this shape and turned into this kind (PyTorch: {@code x.copy_(src)}). */
    public Tensor copy_(Tensor src) {
        return InPlace.copy(this, src);
    }

    // ----- helpers

    /** The loops along an axis. One number (shape ()) counts as an axis of size 1 named 0 or -1, as in PyTorch. */
    Axis axis(int dim) {
        if (shape.rank() == 0) {
            if (dim != 0 && dim != -1) {
                throw new IndexOutOfBoundsException("no axis " + dim + " in one number (only 0 and -1)");
            }
            return new Axis(-1, 1, 1, 1);
        }
        return axisOf(shape, shape.axis(dim));
    }

    static Axis axisOf(Shape shape, int at) {
        int outer = 1;
        int inner = 1;
        for (int i = 0; i < at; i++) {
            outer *= shape.dim(i);
        }
        for (int i = at + 1; i < shape.rank(); i++) {
            inner *= shape.dim(i);
        }
        return new Axis(at, outer, shape.dim(at), inner);
    }

    Shape reduced(Axis axis, boolean keepDim) {
        if (axis.at < 0) {
            return shape;  // one number stays one number
        }
        return keepDim ? shape.with(axis.at, 1) : shape.without(axis.at);
    }

    /** For example "tensor(shape=(2, 3), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])"; a long tensor shows its first 8 numbers. */
    @Override
    public String toString() {
        StringBuilder text = new StringBuilder("tensor(shape=").append(shape);
        if (wide != null) {
            text.append(", dtype=").append(dtype);
        }
        text.append(", [");
        for (int i = 0; i < Math.min(8, numel()); i++) {
            text.append(i == 0 ? "" : ", ");
            if (wide == null) {
                text.append(data[i]);
            } else if (dtype == DType.FLOAT64) {
                text.append(wide[i]);
            } else {
                text.append(dtype == DType.BOOL ? String.valueOf(wide[i] != 0) : String.valueOf((long) wide[i]));
            }
        }
        return text.append(numel() > 8 ? ", ...])" : "])").toString();
    }
}
