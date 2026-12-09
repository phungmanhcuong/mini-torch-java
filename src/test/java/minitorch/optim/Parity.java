package minitorch.optim;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.io.Json;
import minitorch.nn.Parameter;

/**
 * What real PyTorch did, step by step: the files in src/test/resources/parity/optim/, written by
 * tools/record_optim_parity.py. Also the small problem every optimizer is run on: fit y = X w + b by least squares.
 */
final class Parity {
    private Parity() {
    }

    /** A recorded file as plain values. */
    static Map<String, Object> file(String name) {
        try (InputStream in = Parity.class.getResourceAsStream("/parity/optim/" + name)) {
            return Expected.map(Json.parse(new String(in.readAllBytes(), StandardCharsets.UTF_8)));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** The cases of a recorded file, by name, in the order written. */
    static Map<String, Map<String, Object>> cases(String name) {
        Map<String, Map<String, Object>> byName = new LinkedHashMap<>();
        for (Object item : Expected.list(file(name).get("cases"))) {
            Map<String, Object> one = Expected.map(item);
            byName.put((String) one.get("name"), one);
        }
        return byName;
    }

    static double number(Object value) {
        return ((Number) value).doubleValue();
    }

    /** The least-squares problem with PyTorch's data and starting weights. */
    static final class Problem {
        final Tensor x;
        final Tensor y;
        final Parameter w;
        final Parameter b;
        final int steps;

        Problem() {
            Map<String, Object> recorded = Expected.map(file("optimizers.json").get("problem"));
            x = Expected.tensor(recorded.get("x"));
            y = Expected.tensor(recorded.get("y"));
            w = new Parameter(Expected.tensor(recorded.get("w")));
            b = new Parameter(Expected.tensor(recorded.get("b")));
            steps = ((Number) recorded.get("steps")).intValue();
        }

        List<Parameter> both() {
            return List.of(w, b);
        }

        /** The mean of (X w + b - y) squared. */
        Tensor loss() {
            return x.matmul(w).add(b).sub(y).pow(2).mean();
        }

        /** Fails unless both weights are PyTorch's after this step. */
        void assertWeights(Object recorded, String what) {
            List<Tensor> expected = Expected.tensors(recorded);
            Expected.assertSame(expected.get(0), w, what + ": w");
            Expected.assertSame(expected.get(1), b, what + ": b");
        }
    }
}
