package minitorch.io;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Tensor;

/**
 * A whole training state in one file: the model's weights, the optimizer's and the schedule's state, the epoch, ...
 * (PyTorch: {@code torch.save(checkpoint, path)} and {@code torch.load(path)} of a dict):
 *
 * <pre>
 * Map&lt;String, Object&gt; checkpoint = new LinkedHashMap&lt;&gt;();
 * checkpoint.put("model", model.stateDict());
 * checkpoint.put("optimizer", optimizer.stateDict());
 * checkpoint.put("scheduler", schedule.stateDict());
 * checkpoint.put("epoch", epoch);
 * Checkpoint.save(checkpoint, Path.of("run.safetensors"));
 *
 * Map&lt;String, Object&gt; saved = Checkpoint.load(Path.of("run.safetensors"));
 * model.loadStateDict(Checkpoint.tensors(saved.get("model")));
 * optimizer.loadStateDict(Checkpoint.map(saved.get("optimizer")));
 * schedule.loadStateDict(Checkpoint.map(saved.get("scheduler")));
 * </pre>
 *
 * <p>What can be saved: maps with text keys, lists, tensors, numbers, true/false, text and null, nested in any way.
 * A whole number comes back as a Long, a number with a fraction as a Double (an Integer or a Float saved comes back
 * as those), so read numbers as {@code ((Number) value).intValue()} and the like.
 *
 * <p><b>The format</b> is a safetensors file ({@link Safetensors}), so it never runs code when read, unlike
 * PyTorch's pickle files. Each tensor is stored under its path in the tree, the keys joined with "/"
 * ("model/fc.weight", "optimizer/state/0/exp_avg"), as 32-bit floats. The file's notes ({@code __metadata__}) hold
 * "format": "minitorch-checkpoint", "version": "1" and "tree": the whole tree as JSON, where a tensor is
 * {@code {"$tensor": "<its name>"}} and a number JSON cannot write is {@code {"$float": "inf"}}, {@code "-inf"} or
 * {@code "nan"}. {@code tools/checkpoint.py} reads and writes the same files in Python, and turns an optimizer's
 * state into PyTorch's layout and back, so a run can move between PyTorch and this library.
 */
public final class Checkpoint {
    /** The value of the note "format". */
    public static final String FORMAT = "minitorch-checkpoint";
    private static final String VERSION = "1";
    private static final String TENSOR = "$tensor";
    private static final String FLOAT = "$float";

    private Checkpoint() {
    }

    /** Writes the tree to the file. */
    public static void save(Map<String, ?> tree, Path file) {
        Map<String, Tensor> tensors = new LinkedHashMap<>();
        StringBuilder json = new StringBuilder();
        write(tree, "", tensors, json);
        Map<String, String> notes = new LinkedHashMap<>();
        notes.put("format", FORMAT);
        notes.put("version", VERSION);
        notes.put("tree", json.toString());
        Safetensors.save(tensors, notes, file);
    }

    /** Reads a tree that {@link #save} (or {@code tools/checkpoint.py}) wrote. */
    public static Map<String, Object> load(Path file) {
        Safetensors.Contents contents = Safetensors.read(file);
        Map<String, String> notes = contents.metadata();
        if (!FORMAT.equals(notes.get("format")) || !notes.containsKey("tree")) {
            throw new IllegalArgumentException(file + " is a safetensors file but not a checkpoint; read its tensors "
                                               + "with Safetensors.load");
        }
        if (!VERSION.equals(notes.get("version"))) {
            throw new IllegalArgumentException(file + " is a checkpoint of version " + notes.get("version")
                                               + "; this library reads version " + VERSION);
        }
        Map<String, Tensor> unused = new LinkedHashMap<>(contents.tensors());
        Object tree = read(Json.parse(notes.get("tree")), contents.tensors(), unused, file);
        if (!unused.isEmpty()) {
            throw new IllegalArgumentException(file + ": the tensors " + unused.keySet() + " are not in the tree");
        }
        if (!(tree instanceof Map<?, ?>)) {
            throw new IllegalArgumentException(file + ": the tree is not a map");
        }
        return map(tree);
    }

    /** A value of a loaded tree as a map, such as an optimizer's saved state. */
    @SuppressWarnings("unchecked")
    public static Map<String, Object> map(Object value) {
        if (!(value instanceof Map<?, ?>)) {
            throw new IllegalArgumentException("not a map: " + describe(value));
        }
        return (Map<String, Object>) value;
    }

    /** A value of a loaded tree as tensors by name, such as a model's weights. */
    public static Map<String, Tensor> tensors(Object value) {
        Map<String, Tensor> out = new LinkedHashMap<>();
        map(value).forEach((name, tensor) -> {
            if (!(tensor instanceof Tensor t)) {
                throw new IllegalArgumentException(name + " is not a tensor: " + describe(tensor));
            }
            out.put(name, t);
        });
        return out;
    }

    private static String describe(Object value) {
        return value == null ? "null" : value.getClass().getSimpleName();
    }

    private static void write(Object value, String path, Map<String, Tensor> tensors, StringBuilder json) {
        if (value instanceof Map<?, ?> map) {
            json.append('{');
            int written = 0;
            for (Map.Entry<?, ?> entry : map.entrySet()) {
                if (!(entry.getKey() instanceof String key) || key.startsWith("$")) {
                    throw new IllegalArgumentException("a key must be text that does not start with $: "
                                                       + entry.getKey() + " at " + where(path));
                }
                json.append(written++ > 0 ? "," : "").append(Json.quote(key)).append(':');
                write(entry.getValue(), join(path, key), tensors, json);
            }
            json.append('}');
        } else if (value instanceof List<?> list) {
            json.append('[');
            for (int i = 0; i < list.size(); i++) {
                json.append(i > 0 ? "," : "");
                write(list.get(i), join(path, Integer.toString(i)), tensors, json);
            }
            json.append(']');
        } else if (value instanceof Tensor tensor) {
            if (tensors.containsKey(path)) {
                throw new IllegalArgumentException("two tensors would have the name " + path + "; a key must not "
                                                   + "hold \"/\" where that makes two paths alike");
            }
            tensors.put(path, tensor);
            json.append("{\"" + TENSOR + "\":").append(Json.quote(path)).append('}');
        } else if (value instanceof Double || value instanceof Float) {
            double number = ((Number) value).doubleValue();
            if (Double.isNaN(number) || Double.isInfinite(number)) {
                String text = Double.isNaN(number) ? "nan" : number > 0 ? "inf" : "-inf";
                json.append("{\"" + FLOAT + "\":\"").append(text).append("\"}");
            } else {
                json.append(Double.toString(number));  // the shortest text that reads back as the same double
            }
        } else if (value instanceof Long || value instanceof Integer || value instanceof Short
                   || value instanceof Byte) {
            json.append(((Number) value).longValue());
        } else if (value instanceof Boolean || value == null) {
            json.append(value);
        } else if (value instanceof String text) {
            json.append(Json.quote(text));
        } else {
            throw new IllegalArgumentException("cannot save a " + describe(value) + " at " + where(path) + "; a "
                                               + "checkpoint holds maps, lists, tensors, numbers, true/false, text "
                                               + "and null");
        }
    }

    private static String join(String path, String key) {
        return path.isEmpty() ? key : path + "/" + key;
    }

    private static String where(String path) {
        return path.isEmpty() ? "the top" : path;
    }

    private static Object read(Object value, Map<String, Tensor> tensors, Map<String, Tensor> unused, Path file) {
        if (value instanceof Map<?, ?> map) {
            if (map.size() == 1 && map.get(TENSOR) instanceof String name) {
                if (!tensors.containsKey(name)) {
                    throw new IllegalArgumentException(file + ": the tree names a tensor " + name + " the file lacks");
                }
                unused.remove(name);
                return tensors.get(name);
            }
            if (map.size() == 1 && map.get(FLOAT) instanceof String text) {
                return switch (text) {
                    case "inf" -> Double.POSITIVE_INFINITY;
                    case "-inf" -> Double.NEGATIVE_INFINITY;
                    case "nan" -> Double.NaN;
                    default -> throw new IllegalArgumentException(file + ": not a number: " + text);
                };
            }
            Map<String, Object> out = new LinkedHashMap<>();
            map.forEach((key, inner) -> out.put((String) key, read(inner, tensors, unused, file)));
            return out;
        }
        if (value instanceof List<?> list) {
            List<Object> out = new ArrayList<>();
            for (Object inner : list) {
                out.add(read(inner, tensors, unused, file));
            }
            return out;
        }
        return value;
    }
}
