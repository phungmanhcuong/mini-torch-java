package minitorch.io;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Weight files and the JSON reader they use. */
class IoTest {
    @TempDir
    Path folder;

    @Test
    void whatIsSavedComesBackBitForBit() {
        Map<String, Tensor> saved = new LinkedHashMap<>();
        saved.put("layer.weight", Torch.tensor(new float[] {1.5f, -0f, Float.MIN_VALUE, Float.MAX_VALUE, 3e-7f, 6f}, 2, 3));
        saved.put("odd \"name\" \\ here", Torch.tensor(7f));
        saved.put("one_number", Tensor.scalar(-2.25f));
        saved.put("empty", Torch.zeros(0, 4));
        Path file = folder.resolve("weights.safetensors");
        Safetensors.save(saved, file);
        Map<String, Tensor> loaded = Safetensors.load(file);
        assertEquals(new ArrayList<>(saved.keySet()), new ArrayList<>(loaded.keySet()));
        saved.forEach((name, tensor) -> {
            assertEquals(tensor.shape(), loaded.get(name).shape(), name);
            for (int i = 0; i < tensor.numel(); i++) {
                assertEquals(Float.floatToRawIntBits(tensor.data()[i]), Float.floatToRawIntBits(loaded.get(name).data()[i]));
            }
        });
    }

    @Test
    void theNumbersStartAtAMultipleOfEightBytes() throws IOException {
        Path file = folder.resolve("w.safetensors");
        Safetensors.save(Map.of("abc", Torch.tensor(1f, 2f, 3f)), file);
        byte[] bytes = Files.readAllBytes(file);
        long header = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).getLong();
        assertEquals(0, header % 8);
        assertEquals(8 + header + 12, bytes.length);
    }

    @Test
    void aFileWrittenByPyTorchIsRead() {
        Map<String, Tensor> start = Safetensors.load(Path.of("expected", "digits_start.safetensors"));
        assertEquals(Shape.of(8, 1, 3, 3), start.get("conv1.weight").shape());
        assertEquals(Shape.of(10, 64), start.get("fc.weight").shape());
        assertEquals(Shape.of(), start.get("bn1.num_batches_tracked").shape(), "a 64-bit whole number in the file");
        assertEquals(0f, start.get("bn1.num_batches_tracked").item());
        assertArrayEquals(new float[] {1f, 1f, 1f, 1f, 1f, 1f, 1f, 1f}, start.get("bn1.running_var").data());
    }

    @Test
    void everyNumberTypeThatIsSupportedIsRead() throws IOException {
        ByteBuffer numbers = ByteBuffer.allocate(8 + 16 + 8 + 4).order(ByteOrder.LITTLE_ENDIAN);
        numbers.putDouble(2.5).putLong(-3L).putLong(4L).putInt(7).putInt(-8).putFloat(1.25f);
        String header = "{\"__metadata__\":{\"format\":\"pt\"},"
            + "\"d\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[0,8]},"
            + "\"l\":{\"dtype\":\"I64\",\"shape\":[2],\"data_offsets\":[8,24]},"
            + "\"i\":{\"dtype\":\"I32\",\"shape\":[2],\"data_offsets\":[24,32]},"
            + "\"f\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[32,36]}}";
        Map<String, Tensor> loaded = Safetensors.load(file(header, numbers.array()));
        assertEquals(List.of("d", "l", "i", "f"), new ArrayList<>(loaded.keySet()));
        assertArrayEquals(new float[] {2.5f}, loaded.get("d").data());
        assertArrayEquals(new float[] {-3f, 4f}, loaded.get("l").data());
        assertArrayEquals(new float[] {7f, -8f}, loaded.get("i").data());
        assertEquals(1.25f, loaded.get("f").item());
    }

    /**
     * The two 16-bit kinds. BF16 is the top half of a 32-bit float; F16 has its own layout. The bit patterns below
     * are, in F16: 1.0, -2.0, 0.5, the smallest number above 0 (2^-24), infinity, 65504 (the biggest), -0.0.
     */
    @Test
    void sixteenBitNumbersAreRead() throws IOException {
        short[] halves = {0x3C00, (short) 0xC000, 0x3800, 0x0001, 0x7C00, 0x7BFF, (short) 0x8000};
        float[] expected = {1f, -2f, 0.5f, (float) Math.pow(2, -24), Float.POSITIVE_INFINITY, 65504f, -0f};
        float[] brain = {1f, -2f, 0.5f, 3.140625f, Float.POSITIVE_INFINITY, -1e30f, 0f};
        ByteBuffer numbers = ByteBuffer.allocate(28).order(ByteOrder.LITTLE_ENDIAN);
        for (short half : halves) {
            numbers.putShort(half);
        }
        for (float value : brain) {
            numbers.putShort((short) (Float.floatToRawIntBits(value) >>> 16));
        }
        String header = "{\"h\":{\"dtype\":\"F16\",\"shape\":[7],\"data_offsets\":[0,14]},"
            + "\"b\":{\"dtype\":\"BF16\",\"shape\":[7],\"data_offsets\":[14,28]}}";
        Map<String, Tensor> loaded = Safetensors.load(file(header, numbers.array()));
        for (int i = 0; i < expected.length; i++) {
            assertEquals(Float.floatToRawIntBits(expected[i]), Float.floatToRawIntBits(loaded.get("h").data()[i]), "F16 " + i);
            float top = Float.intBitsToFloat(Float.floatToRawIntBits(brain[i]) & 0xFFFF0000);
            assertEquals(top, loaded.get("b").data()[i], "BF16 " + i);
        }
        assertTrue(Float.isNaN(Safetensors.half((short) 0x7E00)));
        assertEquals(-(float) Math.pow(2, -24), Safetensors.half((short) 0x8001), "minus 2^-24");
    }

    @Test
    void aWrongFileIsRefused() throws IOException {
        byte[] four = new byte[16];
        String good = "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
        assertEquals(4, Safetensors.load(file(good, four)).get("a").numel());
        for (String header : List.of(
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[5],\"data_offsets\":[0,16]}}",    // the shape needs 20 bytes
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[4,20]}}",    // past the end of the file
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,0]}}",    // ends before it starts
                "{\"a\":{\"dtype\":\"U8\",\"shape\":[16],\"data_offsets\":[0,16]}}",    // a type that is not supported
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4.5],\"data_offsets\":[0,16]}}",  // not a whole number
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4]}}",                            // no place
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[9223372036854775791,9223372036854775807]}}",
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[1e300,1e300]}}",
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[100000,100000],\"data_offsets\":[0,16]}}",  // too many numbers
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[1e12],\"data_offsets\":[0,16]}}",
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[-4],\"data_offsets\":[0,16]}}",
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4.0],\"data_offsets\":[0,16]}}",  // safetensors 0.7.0 refuses
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16e0]}}",  // these two as well
                "{\"a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[-0,16]}}",   // and "minus zero"
                "{\"a\":5}",
                "[1,2]",
                "{\"a\":")) {
            assertThrows(IllegalArgumentException.class, () -> Safetensors.load(file(header, four)), header);
        }
        // What Python's safetensors refuses too (checked with safetensors 0.7.0): bytes that belong to no tensor,
        // two tensors in one place, a gap, three numbers for a place. Tensors listed out of order are fine.
        byte[] eight = new byte[8];
        byte[] twelve = new byte[12];
        String a04 = "\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}";
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(file("{" + a04 + "}", eight)));
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(file(
            "{" + a04 + ",\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}", new byte[4])));
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(file(
            "{" + a04 + ",\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,12]}}", twelve)));
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(file(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4,8]}}", eight)));
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(file(
            "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0]}}", new byte[4])));
        assertEquals(List.of("b", "a"), new ArrayList<>(Safetensors.load(file(
            "{\"b\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}," + a04 + "}", eight)).keySet()));
        // An empty tensor may share its place with the start of another (safetensors 0.7.0 reads this file).
        assertEquals(2, Safetensors.load(file("{" + a04 + ",\"e\":{\"dtype\":\"F32\",\"shape\":[0],\"data_offsets\":[0,0]}}",
                                              new byte[4])).size());
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(file("{\"__metadata__\":123," + a04 + "}", new byte[4])));
        assertThrows(IllegalArgumentException.class,
                     () -> Safetensors.load(file("{\"__metadata__\":{\"k\":1}," + a04 + "}", new byte[4])));
        assertEquals(1, Safetensors.load(file("{\"__metadata__\":{\"k\":\"v\"}," + a04 + "}", new byte[4])).size());
        assertThrows(IllegalArgumentException.class,
                     () -> Safetensors.save(Map.of("__metadata__", Torch.zeros(1)), folder.resolve("m")));
        byte[] badText = "{\"w?\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}".getBytes(StandardCharsets.UTF_8);
        badText[3] = (byte) 0xFF;  // not UTF-8; safetensors 0.7.0 refuses such a header too
        Path notText = folder.resolve("not-text");
        Files.write(notText, ByteBuffer.allocate(8 + badText.length + 4).order(ByteOrder.LITTLE_ENDIAN)
            .putLong(badText.length).put(badText).array());
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(notText));
        assertThrows(IllegalArgumentException.class,
                     () -> Safetensors.save(Map.of("\uD800", Torch.zeros(1)), folder.resolve("half")));
        assertThrows(IllegalArgumentException.class, () -> Json.parse("\"\\ud800\""), "safetensors refuses it too");
        assertThrows(IllegalArgumentException.class, () -> Json.parse("\"\\udc00\\ud800\""));
        assertEquals("\uD83D\uDE00", Json.parse("\"\\ud83d\\ude00\""));
        Path shortFile = folder.resolve("short");
        Files.write(shortFile, new byte[] {1, 2, 3});
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(shortFile));
        Path longHeader = folder.resolve("long");
        Files.write(longHeader, ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN).putLong(1L << 40).array());
        assertThrows(IllegalArgumentException.class, () -> Safetensors.load(longHeader));
        assertThrows(UncheckedIOException.class, () -> Safetensors.load(folder.resolve("missing")));
    }

    private Path file(String header, byte[] numbers) throws IOException {
        byte[] text = header.getBytes(StandardCharsets.UTF_8);
        ByteBuffer out = ByteBuffer.allocate(8 + text.length + numbers.length).order(ByteOrder.LITTLE_ENDIAN);
        out.putLong(text.length).put(text).put(numbers);
        Path file = folder.resolve("made-" + Math.abs(header.hashCode()) + ".safetensors");
        Files.write(file, out.array());
        return file;
    }

    @Test
    void jsonValuesAreRead() {
        Object value = Json.parse(" {\"a\": [1, -2.5e3, true, false, null, \"x\\n\\u0041\\\"\\\\/\"], \"b\": {}, \"c\": []} ");
        Map<?, ?> map = (Map<?, ?>) value;
        assertEquals(List.of("a", "b", "c"), new ArrayList<>(map.keySet()));
        List<?> a = (List<?>) map.get("a");
        assertEquals(1L, a.get(0), "written as a whole number: a Long");
        assertEquals(1.0, Json.parse("1.0"));
        assertEquals(-0.0, Json.parse("-0"));
        assertEquals(0L, Json.parse("0"));
        assertEquals(100.0, Json.parse("1e2"));
        assertEquals(1e19, Json.parse("10000000000000000000"), "too big for a Long: a Double");
        assertEquals(-2500.0, a.get(1));
        assertEquals(Boolean.TRUE, a.get(2));
        assertEquals(Boolean.FALSE, a.get(3));
        assertNull(a.get(4));
        assertEquals("x\nA\"\\/", a.get(5));
        assertEquals("\"a\\\"b\\\\c\\u000a\"", Json.quote("a\"b\\c\n"));
        assertEquals("a\"b\\c\n", Json.parse(Json.quote("a\"b\\c\n")));
    }

    @Test
    void textNestedTooDeepIsRefusedBeforeItUsesUpTheStack() {
        assertEquals(1, ((List<?>) Json.parse("[".repeat(64) + "]".repeat(64))).size());
        assertThrows(IllegalArgumentException.class, () -> Json.parse("[".repeat(65) + "]".repeat(65)));
        assertThrows(IllegalArgumentException.class, () -> Json.parse("[".repeat(1_000_000)));
        assertThrows(IllegalArgumentException.class, () -> Json.parse("{\"a\":".repeat(100_000)));
        Object flat = Json.parse("[" + "[],".repeat(1000) + "{}]");
        assertEquals(1001, ((List<?>) flat).size(), "many values side by side are not deep");
    }

    @Test
    void textThatIsNotJsonIsRefused() {
        for (String text : List.of("", "{", "[1,", "{\"a\" 1}", "{a: 1}", "\"open", "tru", "1 2", "[1,]", "\"\\q\"",
                                   "\"\\u12\"", "\"\\uzzzz\"", "{\"a\":1,}", "-", "\"a\\",
                                   "+1", ".5", "1.", "01", "1e309", "-1e309", "1e", "\"a\nb\"", "\"\\u+041\"",
                                   "\"\\u-001\"", "Infinity", "NaN")) {
            assertThrows(IllegalArgumentException.class, () -> Json.parse(text), text);
        }
    }
}
