package minitorch.io;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Shape;
import minitorch.Tensor;

/**
 * Weights in a file, in the "safetensors" format, which Python reads too ({@code safetensors.torch.load_file}); it
 * stands in for PyTorch's {@code torch.save(model.state_dict(), path)}.
 *
 * <pre>
 * Safetensors.save(model.stateDict(), Path.of("model.safetensors"));
 * model.loadStateDict(Safetensors.load(Path.of("model.safetensors")));
 * </pre>
 *
 * The file is: 8 bytes holding the length of the header; the header, JSON text that gives each tensor's name, number
 * type, shape and place; then the numbers of all the tensors, one after another, lowest byte first. Unlike Python's
 * pickle files, reading one cannot run code. In Python, read and write these files with the {@code safetensors}
 * package; {@code torch.load} does not read them.
 *
 * <p>Writing always uses 32-bit floats (F32). Notes about the file ({@code __metadata__}) are written and read
 * with {@link #save(Map, Map, Path)} and {@link #read}; {@link Checkpoint} keeps a whole training state that way.
 * Reading also takes 64-bit floats, the two 16-bit kinds (F16 and
 * BF16, which big models are often stored in) and 32- and 64-bit whole numbers (a file saved by PyTorch has those
 * for counters), and turns them all into 32-bit floats.
 */
public final class Safetensors {
    private static final long MAX_HEADER = 100_000_000L;  // the format's own limit
    private static final String METADATA = "__metadata__";

    private Safetensors() {
    }

    /** What a file holds: its tensors by name, and its notes ({@code __metadata__}, empty when there are none). */
    public record Contents(Map<String, Tensor> tensors, Map<String, String> metadata) {
    }

    /** Writes the tensors, in the map's order, under their names. */
    public static void save(Map<String, ? extends Tensor> tensors, Path file) {
        save(tensors, Map.of(), file);
    }

    /**
     * Writes the tensors and notes about the file: names with a text each, which Python's {@code safetensors} gives
     * as {@code safe_open(path, "pt").metadata()} (PyTorch: {@code save_file(tensors, path, metadata)}).
     */
    public static void save(Map<String, ? extends Tensor> tensors, Map<String, String> metadata, Path file) {
        StringBuilder header = new StringBuilder("{");
        if (!metadata.isEmpty()) {
            header.append(Json.quote(METADATA)).append(":{");
            int written = 0;
            for (Map.Entry<String, String> note : metadata.entrySet()) {
                header.append(written++ > 0 ? "," : "").append(Json.quote(note.getKey())).append(':')
                    .append(Json.quote(note.getValue()));
            }
            header.append('}');
        }
        long offset = 0;
        for (Map.Entry<String, ? extends Tensor> entry : tensors.entrySet()) {
            if (entry.getKey().equals(METADATA)) {
                throw new IllegalArgumentException("the name " + METADATA + " is kept for notes about the file");
            }
            long end = offset + 4L * entry.getValue().numel();
            String shape = entry.getValue().shape().toString();
            header.append(header.length() > 1 ? "," : "").append(Json.quote(entry.getKey()))
                .append(":{\"dtype\":\"F32\",\"shape\":[").append(shape, 1, shape.length() - 1)
                .append("],\"data_offsets\":[").append(offset).append(',').append(end).append("]}");
            offset = end;
        }
        header.append('}');
        byte[] headerBytes = utf8(header);
        while (headerBytes.length % 8 != 0) {
            headerBytes = utf8(header.append(' '));  // so that the numbers start at a multiple of 8 bytes
        }
        if (headerBytes.length > MAX_HEADER) {
            throw new IllegalArgumentException("the names make a header of " + headerBytes.length
                                               + " bytes; the format allows " + MAX_HEADER);
        }
        ByteBuffer out = ByteBuffer.allocate(Math.toIntExact(8L + headerBytes.length + offset))
            .order(ByteOrder.LITTLE_ENDIAN);
        out.putLong(headerBytes.length).put(headerBytes);
        for (Tensor tensor : tensors.values()) {
            for (float value : tensor.data()) {
                out.putFloat(value);
            }
        }
        try {
            Files.write(file, out.array());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** Text as UTF-8 bytes; a name that is not proper text (half of a character pair) is refused, not replaced. */
    private static byte[] utf8(CharSequence text) {
        try {
            ByteBuffer bytes = StandardCharsets.UTF_8.newEncoder().encode(CharBuffer.wrap(text));
            return Arrays.copyOf(bytes.array(), bytes.limit());
        } catch (CharacterCodingException e) {
            throw new IllegalArgumentException("a tensor name is not proper text", e);
        }
    }

    /** Reads every tensor of a file, by name, in the header's order. A file that is cut short or wrong is refused. */
    public static Map<String, Tensor> load(Path file) {
        return read(file).tensors();
    }

    /** Reads every tensor of a file and its notes. A file that is cut short or wrong is refused. */
    public static Contents read(Path file) {
        byte[] bytes;
        try {
            bytes = Files.readAllBytes(file);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        ByteBuffer in = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        if (bytes.length < 8) {
            throw new IllegalArgumentException(file + " is not a safetensors file: it is shorter than 8 bytes");
        }
        long headerLength = in.getLong();
        if (headerLength < 2 || headerLength > MAX_HEADER || 8 + headerLength > bytes.length) {
            throw new IllegalArgumentException(file + " is not a safetensors file: its header length is "
                                               + headerLength);
        }
        int start = (int) (8 + headerLength);
        Object header;
        try {  // a strict decoder: bytes that are not UTF-8 text are refused, not quietly replaced
            header = Json.parse(StandardCharsets.UTF_8.newDecoder()
                .decode(ByteBuffer.wrap(bytes, 8, (int) headerLength)).toString());
        } catch (CharacterCodingException e) {
            throw new IllegalArgumentException(file + ": the header is not UTF-8 text", e);
        }
        if (!(header instanceof Map<?, ?> entries)) {
            throw new IllegalArgumentException(file + ": the header is not a JSON object");
        }
        Map<String, Tensor> tensors = new LinkedHashMap<>();
        Map<String, String> metadata = new LinkedHashMap<>();
        List<long[]> places = new ArrayList<>();
        for (Map.Entry<?, ?> entry : entries.entrySet()) {
            String name = (String) entry.getKey();
            if (name.equals(METADATA)) {  // notes about the file, not a tensor: names with a text each
                if (entry.getValue() != null && (!(entry.getValue() instanceof Map<?, ?> notes)
                                                 || !notes.values().stream().allMatch(String.class::isInstance))) {
                    throw new IllegalArgumentException(file + ": " + METADATA + " must be names with a text each");
                }
                if (entry.getValue() != null) {
                    ((Map<?, ?>) entry.getValue()).forEach((key, value) -> metadata.put((String) key, (String) value));
                }
                continue;
            }
            try {
                tensors.put(name, tensor((Map<?, ?>) entry.getValue(), in, start, bytes.length, places));
            } catch (ClassCastException | NullPointerException | ArithmeticException e) {  // also: a size too big
                throw new IllegalArgumentException(file + ": the header entry of " + name + " is not as expected", e);
            }
        }
        // As the format asks: the tensors' places, in order, cover the numbers exactly: no gap, no overlap, no rest.
        places.sort((a, b) -> a[0] != b[0] ? Long.compare(a[0], b[0]) : Long.compare(a[1], b[1]));  // empty ones first
        long expected = 0;
        for (long[] place : places) {
            if (place[0] != expected) {
                throw new IllegalArgumentException(file + ": the tensors' places overlap or leave a gap at byte "
                                                   + expected);
            }
            expected = place[1];
        }
        if (expected != bytes.length - start) {
            throw new IllegalArgumentException(file + ": " + (bytes.length - start - expected)
                                               + " bytes after the last tensor belong to no tensor");
        }
        return new Contents(tensors, metadata);
    }

    private static Tensor tensor(Map<?, ?> entry, ByteBuffer in, int start, int fileLength, List<long[]> places) {
        String dtype = (String) entry.get("dtype");
        List<?> sizes = (List<?>) entry.get("shape");
        List<?> offsets = (List<?>) entry.get("data_offsets");
        int[] shape = new int[sizes.size()];
        for (int i = 0; i < shape.length; i++) {
            shape[i] = Math.toIntExact(whole(sizes.get(i)));
        }
        Shape tensorShape = Shape.of(shape);
        int width = switch (dtype) {
            case "F16", "BF16" -> 2;
            case "F32", "I32" -> 4;
            case "F64", "I64" -> 8;
            default -> throw new IllegalArgumentException("the number type " + dtype + " is not supported (F32, F64, "
                                                          + "F16, BF16, I32 and I64 are)");
        };
        if (offsets.size() != 2) {
            throw new IllegalArgumentException("a place is two numbers, begin and end; got " + offsets.size());
        }
        long begin = whole(offsets.get(0));
        long end = whole(offsets.get(1));
        if (begin < 0 || end < begin || end > fileLength - start  // written so that a huge number cannot wrap around
                || end - begin != (long) width * tensorShape.count()) {
            throw new IllegalArgumentException("the place " + begin + ".." + end + " does not fit a " + dtype
                                               + " tensor of shape " + tensorShape + " in a file of " + fileLength
                                               + " bytes");
        }
        places.add(new long[] {begin, end});
        float[] data = new float[tensorShape.count()];
        int at = (int) (start + begin);
        for (int i = 0; i < data.length; i++, at += width) {
            data[i] = switch (dtype) {
                case "F32" -> in.getFloat(at);
                case "BF16" -> Float.intBitsToFloat((in.getShort(at) & 0xFFFF) << 16);  // the top half of an F32
                case "F16" -> half(in.getShort(at));
                case "F64" -> (float) in.getDouble(at);
                case "I32" -> in.getInt(at);
                default -> in.getLong(at);
            };
        }
        return new Tensor(data, tensorShape);
    }

    /**
     * A 16-bit float (1 sign bit, 5 exponent bits, 10 fraction bits) as a 32-bit one; every such number fits exactly.
     */
    static float half(short bits) {
        int sign = (bits & 0x8000) << 16;
        int exponent = (bits >> 10) & 0x1F;
        int fraction = bits & 0x3FF;
        if (exponent == 0x1F) {  // infinity or NaN
            return Float.intBitsToFloat(sign | 0x7F800000 | (fraction << 13));
        }
        if (exponent == 0) {  // zero, or a number below the smallest normal one: fraction * 2^-24
            float small = fraction * (1f / (1 << 24));
            return sign == 0 ? small : -small;
        }
        return Float.intBitsToFloat(sign | ((exponent + 112) << 23) | (fraction << 13));
    }

    /** A size or a place: it must be written as a whole number (4, not 4.0 or 4e0), as the format asks. */
    private static long whole(Object number) {
        if (!(number instanceof Long value)) {
            throw new IllegalArgumentException("a whole number was expected, got " + number);
        }
        return value;
    }
}
