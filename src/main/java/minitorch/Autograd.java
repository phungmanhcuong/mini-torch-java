package minitorch;

import java.util.function.Function;

/**
 * Gradients asked for directly, and a check that an operation's gradient is right (PyTorch: {@code torch.autograd}).
 */
public final class Autograd {
    private Autograd() {
    }

    /**
     * The gradient of {@code output} with respect to each of {@code inputs}, as new tensors; nobody's .grad changes
     * (PyTorch: {@code torch.autograd.grad(output, inputs)}). {@code output} must be one number. An input that the
     * output does not depend on is refused, as in PyTorch.
     */
    public static Tensor[] grad(Tensor output, Tensor... inputs) {
        return grad(output, inputs, null, false);
    }

    /**
     * {@link #grad(Tensor, Tensor...)} with PyTorch's options: {@code gradOutput} is the gradient to start from
     * (PyTorch: grad_outputs; null for a one-number output), and with {@code allowUnused} an input that the output
     * does not depend on gets null instead of being refused. What differs from PyTorch: the graph is always kept
     * (there is no retain_graph to ask for), and a gradient is plain numbers, so there is no create_graph.
     */
    public static Tensor[] grad(Tensor output, Tensor[] inputs, Tensor gradOutput, boolean allowUnused) {
        Tensor[] found = output.gradients(gradOutput, inputs);
        for (int i = 0; i < found.length; i++) {
            if (found[i] == null && !allowUnused) {
                throw new IllegalStateException("input " + i + " was not used to make the output; pass allowUnused "
                                                + "to get null for it");
            }
        }
        return found;
    }

    /**
     * Checks the gradients of {@code f} at {@code inputs} against small nudges, with PyTorch's defaults: a nudge of
     * 0.000001, and each slope within 0.00001 plus 1 part in 1,000 of the nudged one (PyTorch:
     * {@code torch.autograd.gradcheck(f, inputs)}). Fails with an IllegalStateException that names the first slope
     * that is off.
     */
    public static boolean gradcheck(Function<Tensor[], Tensor> f, Tensor... inputs) {
        return gradcheck(f, inputs, 1e-6, 1e-5, 1e-3, true);
    }

    /**
     * For every number of every input that wants a gradient, and every number of the result: the slope that
     * backward() gives must agree with (f(x + eps) - f(x - eps)) / (2 eps). The inputs that want a gradient must
     * be FLOAT64: 32-bit numbers are too rough for a nudge this small. f must give the same result for the same
     * inputs (no random numbers inside).
     *
     * @return whether every slope agrees; with {@code raiseException} a slope that is off is an exception instead
     */
    public static boolean gradcheck(Function<Tensor[], Tensor> f, Tensor[] inputs, double eps, double atol,
                                    double rtol, boolean raiseException) {
        for (Tensor input : inputs) {
            if (input.requiresGrad() && input.dtype() != DType.FLOAT64) {
                throw new IllegalArgumentException("gradcheck needs FLOAT64 inputs; one is " + input.dtype());
            }
        }
        Tensor out = f.apply(inputs);
        int outputs = out.numel();
        for (int t = 0; t < inputs.length; t++) {
            if (!inputs[t].requiresGrad()) {
                continue;
            }
            double[][] nudged = nudged(f, inputs, inputs[t].wideData(), outputs, eps);
            double[][] found = found(out, inputs[t], outputs);
            String problem = compare(found, nudged, atol, rtol);
            if (problem != null) {
                if (raiseException) {
                    throw new IllegalStateException("gradcheck: input " + t + ", " + problem);
                }
                return false;
            }
        }
        return true;
    }

    /** slopes[o][j]: how output number o moves when number j of {@code numbers} (an input's own array) is nudged. */
    private static double[][] nudged(Function<Tensor[], Tensor> f, Tensor[] inputs, double[] numbers, int outputs,
                                     double eps) {
        double[][] slopes = new double[outputs][numbers.length];
        try (Tensor.NoGrad off = Torch.noGrad()) {
            for (int j = 0; j < numbers.length; j++) {
                double kept = numbers[j];
                numbers[j] = kept + eps;
                double[] up = f.apply(inputs).toDoubleArray();
                numbers[j] = kept - eps;
                double[] down = f.apply(inputs).toDoubleArray();
                numbers[j] = kept;
                for (int o = 0; o < outputs; o++) {
                    slopes[o][j] = (up[o] - down[o]) / (2.0 * eps);
                }
            }
        }
        return slopes;
    }

    /** slopes[o][j] from backward(): one pass per output number, started from 1 at that number and 0 elsewhere. */
    private static double[][] found(Tensor out, Tensor input, int outputs) {
        double[][] slopes = new double[outputs][];
        for (int o = 0; o < outputs; o++) {
            double[] start = new double[outputs];
            start[o] = 1.0;
            Tensor reached = out.requiresGrad()
                ? out.gradients(Tensor.ofWide(start, DType.FLOAT64, out.shape()), new Tensor[] {input})[0] : null;
            slopes[o] = reached == null ? new double[input.numel()] : reached.toDoubleArray();
        }
        return slopes;
    }

    private static String compare(double[][] found, double[][] nudged, double atol, double rtol) {
        for (int o = 0; o < found.length; o++) {
            for (int j = 0; j < found[o].length; j++) {
                if (!(Math.abs(found[o][j] - nudged[o][j]) <= atol + rtol * Math.abs(nudged[o][j]))) {  // a NaN fails
                    return "number " + j + ", output number " + o + ": backward() says " + found[o][j]
                           + ", a nudge says " + nudged[o][j];
                }
            }
        }
        return null;
    }
}
