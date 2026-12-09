package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;
import java.util.function.Supplier;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/**
 * Starting weights. Random numbers cannot be compared one by one (Java's generator is not PyTorch's), so each case
 * draws 60,000 numbers and compares how they are spread with what PyTorch's 60,000 gave (init.json): the mean, the
 * spread, the two ends when the numbers have ends, and five cut points (below which 10, 25, 50, 75 and 90 percent of
 * the numbers lie), which tell an even spread from a bell curve.
 */
class InitTest {
    private static final Map<String, Supplier<Tensor>> CASES = new LinkedHashMap<>();
    /** The cases whose numbers are spread evenly between two ends, or cut off there: the ends are compared too. */
    private static final List<String> WITH_ENDS = List.of("uniform", "trunc", "linear", "conv1d", "conv2d",
                                                          "conv_transpose", "bilinear", "out_proj", "lstm",
                                                          "gru");

    private static Tensor table() {
        return Tensor.zeros(300, 200);
    }

    static {
        CASES.put("uniform", () -> Init.uniform(table(), -0.3, 0.7));
        CASES.put("normal", () -> Init.normal(table(), 0.5, 2.0));
        CASES.put("xavier_uniform", () -> Init.xavierUniform(table()));
        CASES.put("xavier_uniform_gain", () -> Init.xavierUniform(table(), Init.calculateGain("tanh")));
        CASES.put("xavier_normal", () -> Init.xavierNormal(table()));
        CASES.put("xavier_normal_conv", () -> Init.xavierNormal(Tensor.zeros(40, 30, 5, 5), 2.0));
        CASES.put("kaiming_uniform", () -> Init.kaimingUniform(table()));
        CASES.put("kaiming_uniform_fan_out_relu",
                  () -> Init.kaimingUniform(table(), 0.0, Init.FanMode.FAN_OUT, "relu"));
        CASES.put("kaiming_uniform_leaky", () -> Init.kaimingUniform(table(), 0.2, Init.FanMode.FAN_IN, "leaky_relu"));
        CASES.put("kaiming_normal", () -> Init.kaimingNormal(table()));
        CASES.put("kaiming_normal_conv_fan_out",
                  () -> Init.kaimingNormal(Tensor.zeros(40, 30, 5, 5), 0.0, Init.FanMode.FAN_OUT, "relu"));
        CASES.put("trunc_normal", () -> Init.truncNormal(table()));
        CASES.put("trunc_normal_shifted", () -> Init.truncNormal(table(), 1.0, 0.5, 0.8, 2.5));
        CASES.put("orthogonal_tall", () -> Init.orthogonal(table()));
        CASES.put("orthogonal_wide", () -> Init.orthogonal(Tensor.zeros(200, 300), 2.0));
        CASES.put("linear.weight", () -> new Linear(200, 300).weight());
        CASES.put("linear.bias", () -> new Linear(4, 60000).bias());
        CASES.put("conv2d.weight", () -> new Conv2d(30, 40, 5).weight());
        CASES.put("conv2d.bias", () -> new Conv2d(3, 60000, 2).bias());
        CASES.put("embedding.weight", () -> new Embedding(300, 200).weight());
        CASES.put("bilinear.weight", () -> new Bilinear(40, 30, 50).weight());
        CASES.put("bilinear.bias", () -> new Bilinear(4, 3, 60000).bias());
        CASES.put("conv1d.weight", () -> new Conv1d(30, 400, 5).weight());
        CASES.put("conv2d_groups.weight", () -> new Conv2d(40, 300, 3, 1, 0, 1, 4, true).weight());
        CASES.put("conv_transpose2d.weight", () -> new ConvTranspose2d(40, 60, 5).weight());
        CASES.put("conv_transpose2d.bias", () -> new ConvTranspose2d(2, 60000, 3).bias());
        CASES.put("mha.in_proj_weight", () -> new MultiheadAttention(200, 4).inProjWeight());
        CASES.put("mha.out_proj.weight", () -> new MultiheadAttention(200, 4).outProj().weight());
        CASES.put("lstm.weight_ih_l0", () -> new LSTM(100, 150).namedParameters().get(0).getValue());
        CASES.put("gru.weight_hh_l0", () -> new GRU(10, 150).namedParameters().get(1).getValue());
    }

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        assertEquals(new TreeSet<>(Fixtures.cases("init.json").keySet()), new TreeSet<>(CASES.keySet()));
    }

    @TestFactory
    List<DynamicTest> theNumbersAreSpreadAsPyTorchSpreadsThem() {
        List<DynamicTest> tests = new ArrayList<>();
        Fixtures.cases("init.json").forEach((name, recorded) -> tests.add(DynamicTest.dynamicTest(name, () -> {
            Torch.manualSeed(7);
            sameSpread(name, recorded, CASES.get(name).get(), WITH_ENDS.stream().anyMatch(name::contains));
        })));
        return tests;
    }

    /**
     * Fails unless the tensor's numbers are spread as PyTorch's were. The limits are several times what chance
     * alone moves two honest samples of this size apart, and far below the gap to a wrong formula.
     */
    static void sameSpread(String name, Map<String, Object> recorded, Tensor tensor, boolean withEnds) {
        double[] sorted = new double[tensor.numel()];
        double sum = 0;
        for (int i = 0; i < sorted.length; i++) {
            sorted[i] = tensor.data()[i];
            sum += sorted[i];
        }
        Arrays.sort(sorted);
        int count = sorted.length;
        assertEquals((int) Fixtures.number(recorded, "count"), count, name + ": how many numbers");
        double mean = sum / count;
        double squares = 0;
        for (double value : sorted) {
            squares += (value - mean) * (value - mean);
        }
        double std = Math.sqrt(squares / (count - 1));
        double theirs = Fixtures.number(recorded, "std");
        near(name + ": spread", theirs, std, 0.02 * theirs);
        near(name + ": mean", Fixtures.number(recorded, "mean"), mean, 5 * theirs * Math.sqrt(2.0 / count));
        float[] cuts = Expected.floats(recorded.get("cuts"));
        double[] shares = {0.1, 0.25, 0.5, 0.75, 0.9};
        for (int i = 0; i < shares.length; i++) {
            near(name + ": the number below which " + shares[i] + " of them lie", cuts[i],
                 sorted[(int) (shares[i] * (count - 1))], 0.04 * theirs);
        }
        if (withEnds) {
            double low = Fixtures.number(recorded, "min");
            double high = Fixtures.number(recorded, "max");
            near(name + ": smallest", low, sorted[0], 0.01 * (high - low));
            near(name + ": biggest", high, sorted[count - 1], 0.01 * (high - low));
        }
    }

    private static void near(String what, double theirs, double ours, double allowed) {
        if (!(Math.abs(theirs - ours) <= allowed)) {
            fail(what + " is " + ours + ", PyTorch gives " + theirs + " (allowed difference " + allowed + ")");
        }
    }

    /** The table times itself turned must be the unit table (times gain squared): rows at right angles, length 1. */
    @Test
    void orthogonalRowsOrColumnsStandAtRightAngles() {
        Torch.manualSeed(3);
        Tensor tall = Init.orthogonal(Tensor.zeros(7, 4));
        unit(tall.t().matmul(tall), 4, 1.0);
        Tensor wide = Init.orthogonal(Tensor.zeros(3, 5), 2.0);
        unit(wide.matmul(wide.t()), 3, 4.0);
        Tensor filters = Init.orthogonal(Tensor.zeros(6, 2, 3, 3));  // read as a table of 6 rows and 18 columns
        Tensor asTable = filters.reshape(6, 18);
        unit(asTable.matmul(asTable.t()), 6, 1.0);
        Tensor nothing = Tensor.zeros(0, 3);
        assertSame(nothing, Init.orthogonal(nothing), "PyTorch leaves an empty weight as it is");
        Tensor row = Tensor.zeros(5);
        assertThrows(IllegalArgumentException.class, () -> Init.orthogonal(row));
    }

    private static void unit(Tensor product, int size, double diagonal) {
        for (int r = 0; r < size; r++) {
            for (int c = 0; c < size; c++) {
                assertEquals(r == c ? diagonal : 0.0, product.data()[r * size + c], 1e-5, "place " + r + ", " + c);
            }
        }
    }

    /** The values are the ones PyTorch 2.15 prints for init.calculate_gain and init._calculate_fan_in_and_fan_out. */
    @Test
    void gainsAndFansArePyTorchs() {
        for (String plain : List.of("linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d",
                                    "conv_transpose3d", "sigmoid")) {
            assertEquals(1.0, Init.calculateGain(plain));
        }
        assertEquals(1.6666666666666667, Init.calculateGain("tanh"), 1e-15);
        assertEquals(1.4142135623730951, Init.calculateGain("relu"), 1e-15);
        assertEquals(1.4141428569978354, Init.calculateGain("leaky_relu"), 1e-15);
        assertEquals(1.3867504905630728, Init.calculateGain("leaky_relu", 0.2), 1e-15);
        assertEquals(0.75, Init.calculateGain("selu"));
        assertThrows(IllegalArgumentException.class, () -> Init.calculateGain("swish"));
        assertArrayEquals(new int[] {30, 40}, Init.fans(Tensor.zeros(4, 3, 5, 2)));
        assertArrayEquals(new int[] {3, 4}, Init.fans(Tensor.zeros(4, 3)));
        Tensor row = Tensor.zeros(5);
        assertThrows(IllegalArgumentException.class, () -> Init.fans(row));
        assertThrows(IllegalArgumentException.class, () -> Init.xavierUniform(row));
        Tensor noInputs = Tensor.zeros(3, 0);
        assertThrows(IllegalArgumentException.class, () -> Init.kaimingNormal(noInputs), "PyTorch: a fan of 0");
    }

    @Test
    void zerosOnesAndTheLimitsOfTruncNormal() {
        Tensor t = Torch.randn(2, 3);
        assertSame(t, Init.ones(t));
        assertArrayEquals(new float[] {1, 1, 1, 1, 1, 1}, t.data());
        assertArrayEquals(new float[6], Init.zeros(t).data());
        Torch.manualSeed(1);
        for (float value : Init.truncNormal(Tensor.zeros(2000), 0.0, 1.0, -0.5, 0.25).data()) {
            assertTrue(value >= -0.5f && value <= 0.25f, "inside the limits: " + value);
        }
        assertThrows(IllegalArgumentException.class, () -> Init.truncNormal(t, 0.0, 0.0, -1.0, 1.0));
        assertThrows(IllegalArgumentException.class, () -> Init.truncNormal(t, 0.0, 1.0, 1.0, 1.0));
    }

    /** Against Python's math.erf and math.erfc, and torch.erfinv with 64-bit numbers. */
    @Test
    void theErrorFunctionIsExactToTwelveDigits() {
        double[][] known = {{0.1, 0.1124629160182849, 0.8875370839817152}, {0.5, 0.5204998778130465, 0.4795001221869535},
            {1, 0.8427007929497149, 0.15729920705028513}, {2, 0.9953222650189527, 0.004677734981047265},
            {2.9, 0.9999589021219005, 4.109787809945886e-05}, {3, 0.9999779095030014, 2.2090496998585438e-05},
            {3.5, 0.9999992569016276, 7.430983723414128e-07}, {5, 0.9999999999984626, 1.5374597944280351e-12},
            {-1.3, -0.9340079449406524, 1.9340079449406524}};
        for (double[] row : known) {
            assertEquals(row[1], Erf.erf(row[0]), 1e-13, "erf(" + row[0] + ")");
            assertEquals(row[2], Erf.erfc(row[0]), 1e-10 * row[2], "erfc(" + row[0] + ")");
        }
        assertEquals(0.0, Erf.erf(0.0));
        assertEquals(0.5, Erf.normalCdf(0.0), 1e-15);
        assertEquals(0.4769362762044699, Erf.erfinv(0.5), 1e-12);
        assertEquals(-2.3267537655135153, Erf.erfinv(-0.999), 1e-10);
        assertEquals(3.7665625815775803, Erf.erfinv(0.9999999), 1e-7);
        assertEquals(0.0, Erf.erfinv(0.0));
        assertEquals(Double.POSITIVE_INFINITY, Erf.erfinv(1.0));
        assertEquals(Double.NEGATIVE_INFINITY, Erf.erfinv(-1.0));
        assertTrue(Double.isNaN(Erf.erfinv(1.5)));
    }
}
