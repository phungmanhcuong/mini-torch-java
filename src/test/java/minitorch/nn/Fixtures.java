package minitorch.nn;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;

import minitorch.Expected;
import minitorch.io.Json;

/**
 * What real PyTorch gave for the torch.nn test cases: the files in src/test/resources/nn/, written by
 * tools/record_nn.py. The tests run the same case in Java and compare.
 */
final class Fixtures {
    private Fixtures() {
    }

    /** The cases of one file, by name, in the order written. */
    static Map<String, Map<String, Object>> cases(String file) {
        Map<String, Map<String, Object>> byName = new LinkedHashMap<>();
        for (Object item : Expected.list(Expected.map(Json.parse(read(file))).get("cases"))) {
            Map<String, Object> one = Expected.map(item);
            byName.put((String) one.get("name"), one);
        }
        return byName;
    }

    private static String read(String file) {
        try (InputStream in = Fixtures.class.getResourceAsStream("/nn/" + file)) {
            if (in == null) {
                throw new IllegalArgumentException("there is no file src/test/resources/nn/" + file);
            }
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static double number(Map<String, Object> recorded, String key) {
        return ((Number) recorded.get(key)).doubleValue();
    }
}
