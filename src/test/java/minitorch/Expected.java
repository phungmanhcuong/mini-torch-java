package minitorch;

import static org.junit.jupiter.api.Assertions.fail;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.io.Json;

/**
 * What real PyTorch gave for each test case: the files in expected/, written by tools/record_expected.py. The tests
 * run the same case in Java and compare.
 */
public final class Expected {
    /** How close a number must be to PyTorch's: 1 part in 100,000, or 0.000001 for numbers near 0. */
    public static final double RELATIVE = 1e-5;
    public static final double ABSOLUTE = 1e-6;

    private Expected() {
    }

    /** The cases of one file, by name, in the order written. */
    public static Map<String, Map<String, Object>> cases(String file) {
        Map<String, Map<String, Object>> byName = new LinkedHashMap<>();
        for (Object item : list(map(Json.parse(read(file))).get("cases"))) {
            Map<String, Object> one = map(item);
            byName.put((String) one.get("name"), one);
        }
        return byName;
    }

    public static String read(String file) {
        try {
            return Files.readString(Path.of("expected", file));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @SuppressWarnings("unchecked")
    public static Map<String, Object> map(Object value) {
        return (Map<String, Object>) value;
    }

    @SuppressWarnings("unchecked")
    public static List<Object> list(Object value) {
        return (List<Object>) value;
    }

    /** {"shape": [...], "data": [...]} as a tensor. */
    public static Tensor tensor(Object boxed) {
        Map<String, Object> box = map(boxed);
        return new Tensor(floats(box.get("data")), ints(box.get("shape")));
    }

    public static List<Tensor> tensors(Object boxes) {
        List<Tensor> all = new ArrayList<>();
        for (Object boxed : list(boxes)) {
            all.add(tensor(boxed));
        }
        return all;
    }

    public static float[] floats(Object numbers) {
        List<Object> values = list(numbers);
        float[] out = new float[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = ((Double) values.get(i)).floatValue();
        }
        return out;
    }

    public static int[] ints(Object numbers) {
        List<Object> values = list(numbers);
        int[] out = new int[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = ((Double) values.get(i)).intValue();
        }
        return out;
    }

    /** Fails unless the tensor has PyTorch's shape and each number is within {@link #RELATIVE} of PyTorch's. */
    public static void assertSame(Tensor expected, Tensor actual, String what) {
        assertSame(expected, actual, what, RELATIVE);
    }

    public static void assertSame(Tensor expected, Tensor actual, String what, double relative) {
        if (actual == null) {
            fail(what + ": there is no tensor");
        }
        if (!expected.shape().equals(actual.shape())) {
            fail(what + ": the shape is " + actual.shape() + ", PyTorch gives " + expected.shape());
        }
        float[] e = expected.data();
        float[] a = actual.data();
        for (int i = 0; i < e.length; i++) {
            double allowed = relative * Math.max(Math.abs(e[i]), Math.abs(a[i])) + ABSOLUTE;
            if (!(Math.abs((double) e[i] - a[i]) <= allowed)) {  // written so that a NaN fails
                fail(what + ": number " + i + " is " + a[i] + ", PyTorch gives " + e[i]);
            }
        }
    }
}
