package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;
import java.util.function.Function;

import minitorch.Expected;
import minitorch.Tensor;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/**
 * Every layer and loss against real PyTorch (expected/nn.json): the layer gets PyTorch's weights, then its result,
 * the gradients of its input and of its weights, and its weights and buffers afterwards must be PyTorch's.
 */
class NnTest {
    /** A layer (or none, for a loss) and how the case calls it. */
    private record Setup(Module module, Function<List<Tensor>, Tensor> forward) {
        static Setup of(Module module) {
            return new Setup(module, in -> module.forward(in.get(0)));
        }
    }

    /** The model of tools/record_expected.py's Cnn, with the same names. */
    static final class Cnn extends Module {
        private final Conv2d conv1 = registerModule("conv1", new Conv2d(1, 4, 3, 1, 1));
        private final BatchNorm2d bn1 = registerModule("bn1", new BatchNorm2d(4));
        private final MaxPool2d pool = registerModule("pool", new MaxPool2d(2));
        private final Conv2d conv2 = registerModule("conv2", new Conv2d(4, 6, 3, 1, 1));
        private final Linear fc = registerModule("fc", new Linear(6 * 2 * 2, 10));

        @Override
        public Tensor forward(Tensor x) {
            Tensor h = pool.forward(bn1.forward(conv1.forward(x)).relu());
            h = pool.forward(conv2.forward(h).relu());
            return fc.forward(h.flatten(1));
        }
    }

    private static final Map<String, Function<Map<String, Object>, Setup>> CASES = new LinkedHashMap<>();
    /**
     * Gradients that are exactly 0 by math, where both PyTorch and this library give only rounding noise. A bias
     * right before BatchNorm in training mode is one: BatchNorm takes the batch mean off again, so the bias cannot
     * change the loss. (PyTorch with 64-bit numbers gives 1e-14 there; with 32-bit numbers, 6e-6.)
     */
    private static final java.util.Set<String> ZERO_BY_MATH = java.util.Set.of("cnn_train: conv1.bias");

    private static void layer(String name, java.util.function.Supplier<Module> make) {
        CASES.put(name, recorded -> Setup.of(make.get()));
    }

    static {
        layer("linear", () -> new Linear(4, 3));
        layer("linear_3d", () -> new Linear(4, 3));
        layer("linear_no_bias", () -> new Linear(4, 3, false));
        CASES.put("embedding", recorded -> {
            Embedding table = new Embedding(6, 3);
            return new Setup(table, in -> table.forward(Expected.ints(recorded.get("ints")),
                                                        Expected.ints(recorded.get("ints_shape"))));
        });
        layer("layer_norm", () -> new LayerNorm(8));
        layer("rms_norm", () -> new RMSNorm(8, 1e-5));
        layer("rms_norm_tiny_numbers", () -> new RMSNorm(4, 1e-5));
        layer("conv_3x3_pad_1", () -> new Conv2d(3, 4, 3, 1, 1));
        layer("conv_stride_2", () -> new Conv2d(2, 3, 3, 2, 1));
        layer("conv_no_padding", () -> new Conv2d(1, 2, 3));
        layer("conv_1x1", () -> new Conv2d(3, 2, 1));
        layer("conv_5x5_pad_2", () -> new Conv2d(2, 2, 5, 1, 2));
        layer("conv_2x3_no_bias", () -> new Conv2d(2, 3, 2, 3, 1, 0, false));
        layer("conv_stride_3", () -> new Conv2d(1, 1, 2, 3, 0));
        layer("max_pool_2", () -> new MaxPool2d(2));
        layer("max_pool_2_odd", () -> new MaxPool2d(2));
        layer("max_pool_3_stride_2_pad_1", () -> new MaxPool2d(3, 2, 1));
        layer("max_pool_2_stride_1", () -> new MaxPool2d(2, 1, 0));
        layer("max_pool_negative_pad", () -> new MaxPool2d(2, 2, 1));
        layer("max_pool_ties", () -> new MaxPool2d(2));
        layer("batch_norm_train", () -> new BatchNorm2d(3));
        CASES.put("batch_norm_train_twice", recorded -> {
            BatchNorm2d norm = new BatchNorm2d(3);
            return new Setup(norm, in -> {
                norm.forward(in.get(0));
                return norm.forward(in.get(0).mul(2f).add(1f));
            });
        });
        layer("batch_norm_eval", () -> new BatchNorm2d(3).eval());
        layer("batch_norm_one_image", () -> new BatchNorm2d(2));
        layer("sequential", () -> new Sequential(new Linear(4, 8), new Tanh(), new Linear(8, 3)));
        layer("cnn_train", Cnn::new);
        layer("cnn_eval", () -> new Cnn().eval());
        for (String name : List.of("cross_entropy", "cross_entropy_ignore", "cross_entropy_big")) {
            CASES.put(name, recorded -> new Setup(null, in ->
                new CrossEntropyLoss().forward(in.get(0), Expected.ints(recorded.get("ints")))));
        }
        CASES.put("mse_loss", recorded -> new Setup(null, in -> new MSELoss().forward(in.get(0), in.get(1))));
    }

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        assertEquals(new TreeSet<>(Expected.cases("nn.json").keySet()), new TreeSet<>(CASES.keySet()));
    }

    @TestFactory
    List<DynamicTest> everyLayerGivesWhatPyTorchGives() {
        List<DynamicTest> tests = new ArrayList<>();
        Expected.cases("nn.json").forEach((name, recorded) -> tests.add(DynamicTest.dynamicTest(name, () -> {
            if (!CASES.containsKey(name)) {
                fail("the test has no case named " + name);
            }
            Setup setup = CASES.get(name).apply(recorded);
            Module module = setup.module();
            if (module != null) {
                Map<String, Tensor> state = tensors(recorded.get("state"));
                assertEquals(new ArrayList<>(state.keySet()), new ArrayList<>(module.stateDict().keySet()),
                             name + ": the names of the weights and buffers, in order");
                module.loadStateDict(state);
            }
            List<Tensor> inputs = Expected.tensors(recorded.get("inputs"));
            inputs.forEach(input -> input.requiresGrad(true));
            Tensor out = setup.forward().apply(inputs);
            Expected.assertSame(Expected.tensor(recorded.get("out")), out, name + ": result");
            out.mul(Expected.tensor(recorded.get("weights"))).sum().backward();
            List<Tensor> grads = Expected.tensors(recorded.get("grads"));
            for (int i = 0; i < inputs.size(); i++) {
                Expected.assertSame(grads.get(i), inputs.get(i).grad(), name + ": gradient of input " + i);
            }
            if (module != null) {
                Map<String, Tensor> paramGrads = tensors(recorded.get("param_grads"));
                List<String> names = new ArrayList<>();
                for (Map.Entry<String, Parameter> entry : module.namedParameters()) {
                    names.add(entry.getKey());
                    if (ZERO_BY_MATH.contains(name + ": " + entry.getKey())) {
                        Expected.assertBothNearZero(paramGrads.get(entry.getKey()), entry.getValue().grad(),
                                                    name + ": gradient of " + entry.getKey(), 1e-4);
                        continue;
                    }
                    Expected.assertSame(paramGrads.get(entry.getKey()), entry.getValue().grad(),
                                        name + ": gradient of " + entry.getKey());
                }
                assertEquals(new ArrayList<>(paramGrads.keySet()), names, name + ": the names of the weights");
                Map<String, Tensor> after = tensors(recorded.get("state_after"));
                module.stateDict().forEach((key, value) ->
                    Expected.assertSame(after.get(key), value, name + ": " + key + " afterwards"));
            }
        })));
        return tests;
    }

    private static Map<String, Tensor> tensors(Object boxes) {
        Map<String, Tensor> all = new LinkedHashMap<>();
        Expected.map(boxes).forEach((key, boxed) -> all.put(key, Expected.tensor(boxed)));
        return all;
    }
}
