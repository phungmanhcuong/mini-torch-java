package minitorch;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;
import java.util.function.Function;

import org.junit.jupiter.api.DynamicTest;

import minitorch.io.Json;

/**
 * What real PyTorch gave for small cases, on every kind of number: the files in src/test/resources/fixtures/,
 * written by the tools/record_*_fixtures.py scripts. A test class names the same cases and says how to run each one
 * in Java; {@link #tests} then checks, for every recorded case: the kind, the shape and the numbers of each result,
 * each input's gradient, and (for 64-bit inputs) the gradient once more against small nudges, with no PyTorch
 * involved ({@link Autograd#gradcheck}).
 */
public final class Fixtures {
    /** A case in Java: the inputs in, the results out, in the order PyTorch gave them. */
    public interface Operation extends Function<List<Tensor>, Tensor[]> {
    }

    /** The cases of one test class, by name; a name stands for both name@float64 and name@float32. */
    public static final class Cases {
        private final Map<String, Operation> byName = new LinkedHashMap<>();

        public void many(String name, Operation f) {
            byName.put(name, f);
        }

        public void list(String name, Function<List<Tensor>, Tensor> f) {
            byName.put(name, in -> new Tensor[] {f.apply(in)});
        }

        public void one(String name, Function<Tensor, Tensor> f) {
            byName.put(name, in -> new Tensor[] {f.apply(in.get(0))});
        }

        public void two(String name, java.util.function.BinaryOperator<Tensor> f) {
            byName.put(name, in -> new Tensor[] {f.apply(in.get(0), in.get(1))});
        }
    }

    private Fixtures() {
    }

    private static List<Map<String, Object>> recorded(String file) {
        try (InputStream in = Fixtures.class.getResourceAsStream("/fixtures/" + file)) {
            if (in == null) {
                throw new IllegalStateException("there is no fixture file " + file);
            }
            List<Map<String, Object>> cases = new ArrayList<>();
            Object parsed = Json.parse(new String(in.readAllBytes(), StandardCharsets.UTF_8));
            for (Object item : Expected.list(Expected.map(parsed).get("cases"))) {
                cases.add(Expected.map(item));
            }
            return cases;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static String base(String name) {
        int at = name.indexOf('@');
        return at < 0 ? name : name.substring(0, at);
    }

    /** {"dtype": ..., "shape": [...], "data": [...]} as a tensor; null stays null. */
    public static Tensor tensor(Object boxed) {
        if (boxed == null) {
            return null;
        }
        Map<String, Object> box = Expected.map(boxed);
        List<Object> numbers = Expected.list(box.get("data"));
        double[] values = new double[numbers.size()];
        for (int i = 0; i < values.length; i++) {
            Object value = numbers.get(i);
            values[i] = value instanceof Number number ? number.doubleValue() : special((String) value);
        }
        DType kind = DType.valueOf(((String) box.get("dtype")).toUpperCase(java.util.Locale.ROOT));
        return Tensor.ofWide(values, kind, Shape.of(Expected.ints(box.get("shape"))));
    }

    private static double special(String name) {
        if (name.equals("nan")) {
            return Double.NaN;
        }
        return name.equals("inf") ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
    }

    private static List<Tensor> tensors(Object boxes) {
        List<Tensor> all = new ArrayList<>();
        if (boxes != null) {
            for (Object boxed : Expected.list(boxes)) {
                all.add(tensor(boxed));
            }
        }
        return all;
    }

    /**
     * Fails unless the tensor has PyTorch's kind and shape and each number is close to PyTorch's: equal for whole
     * numbers and true/false; for FLOAT32 as {@link Expected} says; for FLOAT64 within 1 part in 10^10 of itself
     * plus 1 part in 10^12 of the tensor's biggest number.
     */
    public static void assertSame(Tensor expected, Tensor actual, String what) {
        if (actual == null) {
            fail(what + ": there is no tensor");
        }
        assertEquals(expected.dtype(), actual.dtype(), what + ": the kind");
        assertEquals(expected.shape(), actual.shape(), what + ": the shape");
        boolean exact = !expected.dtype().isFloatingPoint();
        double relative = expected.dtype() == DType.FLOAT32 ? Expected.RELATIVE : 1e-10;
        double ofBiggest = expected.dtype() == DType.FLOAT32 ? Expected.OF_BIGGEST : 1e-12;
        double[] e = expected.toDoubleArray();
        double[] a = actual.toDoubleArray();
        double biggest = 1.0;
        for (double value : e) {
            biggest = Double.isFinite(value) ? Math.max(biggest, Math.abs(value)) : biggest;
        }
        for (int i = 0; i < e.length; i++) {
            double allowed = exact ? 0.0 : relative * Math.max(Math.abs(e[i]), Math.abs(a[i])) + ofBiggest * biggest;
            boolean same = Double.compare(e[i], a[i]) == 0 || e[i] == a[i] || Math.abs(e[i] - a[i]) <= allowed;
            if (!same) {
                fail(what + ": number " + i + " is " + a[i] + ", PyTorch gives " + e[i]);
            }
        }
    }

    /** One test per recorded case of the file, and one that the file and the test class hold the same cases. */
    public static List<DynamicTest> tests(String file, Cases cases) {
        List<DynamicTest> tests = new ArrayList<>();
        TreeSet<String> names = new TreeSet<>();
        for (Map<String, Object> recorded : recorded(file)) {
            String name = (String) recorded.get("name");
            names.add(base(name));
            tests.add(DynamicTest.dynamicTest(name, () -> check(name, recorded, cases.byName.get(base(name)))));
        }
        tests.add(DynamicTest.dynamicTest("the file and the test hold the same cases",
            () -> assertEquals(names, new TreeSet<>(cases.byName.keySet()))));
        return tests;
    }

    private static void check(String name, Map<String, Object> recorded, Operation operation) {
        if (operation == null) {
            fail("the test has no case named " + base(name));
        }
        List<Tensor> inputs = tensors(recorded.get("inputs"));
        List<Tensor> expected = tensors(recorded.get("outs"));
        List<Tensor> weights = tensors(recorded.get("weights"));
        List<Tensor> grads = tensors(recorded.get("grads"));
        for (int i = 0; i < grads.size(); i++) {
            if (grads.get(i) != null) {
                inputs.get(i).requiresGrad(true);
            }
        }
        Tensor[] outs = operation.apply(inputs);
        assertEquals(expected.size(), outs.length, name + ": how many results");
        for (int i = 0; i < outs.length; i++) {
            assertSame(expected.get(i), outs[i], name + ": result " + i);
        }
        if (grads.isEmpty()) {
            for (Tensor out : outs) {
                assertEquals(false, out.requiresGrad(), name + ": PyTorch's result wants no gradient");
            }
            return;
        }
        Tensor loss = null;
        for (int i = 0; i < outs.length; i++) {
            if (weights.get(i) != null) {
                Tensor part = outs[i].mul(weights.get(i)).sum().to(DType.FLOAT64);
                loss = loss == null ? part : loss.add(part);
            }
        }
        loss.backward();
        for (int i = 0; i < grads.size(); i++) {
            if (grads.get(i) != null) {
                Tensor found = inputs.get(i).grad();
                assertSame(grads.get(i), found != null ? found : zerosLike(inputs.get(i)),
                           name + ": gradient of input " + i);
            }
        }
        if (Boolean.TRUE.equals(recorded.get("nudge"))) {
            nudge(name, inputs, weights, operation);
        }
    }

    private static Tensor zerosLike(Tensor tensor) {
        return Tensor.ofWide(new double[tensor.numel()], tensor.dtype(), tensor.shape());
    }

    /** The check without PyTorch, when every input that wants a gradient is FLOAT64. */
    private static void nudge(String name, List<Tensor> inputs, List<Tensor> weights, Operation operation) {
        for (Tensor input : inputs) {
            if (input.requiresGrad() && input.dtype() != DType.FLOAT64) {
                return;
            }
        }
        for (int i = 0; i < weights.size(); i++) {
            if (weights.get(i) != null) {
                int result = i;
                try {
                    Autograd.gradcheck(in -> operation.apply(List.of(in))[result], inputs.toArray(new Tensor[0]));
                } catch (IllegalStateException e) {
                    fail(name + ", result " + i + ": " + e.getMessage());
                }
            }
        }
    }
}
