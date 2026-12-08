package minitorch.optim;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.fail;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;
import java.util.function.Function;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.nn.Parameter;
import minitorch.nn.Utils;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/**
 * Every optimizer against real PyTorch (expected/optim.json): from PyTorch's starting weights, 5 steps on PyTorch's
 * gradients must give PyTorch's weights after each step. Also gradient clipping and the learning-rate schedule.
 */
class OptimTest {
    private static final Map<String, Function<List<Parameter>, Optimizer>> OPTIMIZERS = new LinkedHashMap<>();

    static {
        OPTIMIZERS.put("sgd", p -> new SGD(p, 0.1));
        OPTIMIZERS.put("sgd_momentum", p -> new SGD(p, 0.1, 0.9, 0.0));
        OPTIMIZERS.put("sgd_decay", p -> new SGD(p, 0.1, 0.0, 0.1));
        OPTIMIZERS.put("sgd_momentum_decay", p -> new SGD(p, 0.05, 0.9, 0.01));
        OPTIMIZERS.put("sgd_momentum_skip", p -> new SGD(p, 0.1, 0.9, 0.0));
        OPTIMIZERS.put("adam", p -> new Adam(p, 1e-3));
        OPTIMIZERS.put("adam_big_lr", p -> new Adam(p, 0.1));
        OPTIMIZERS.put("adam_decay", p -> new Adam(p, 0.01, 0.9, 0.999, 1e-8, 0.1));
        OPTIMIZERS.put("adam_betas_eps", p -> new Adam(p, 0.01, 0.8, 0.9, 1e-6, 0.0));
        OPTIMIZERS.put("adam_tiny_gradients", p -> new Adam(p, 0.01));
        OPTIMIZERS.put("adam_skip", p -> new Adam(p, 0.01));
        OPTIMIZERS.put("adamw", p -> new AdamW(p, 1e-3));
        OPTIMIZERS.put("adamw_decay", p -> new AdamW(p, 0.01, 0.9, 0.999, 1e-8, 0.5));
        OPTIMIZERS.put("adamw_no_decay", p -> new AdamW(p, 2e-4, 0.9, 0.95, 1e-8, 0.0));
    }

    private static final List<String> OTHER = List.of("clip_long", "clip_short", "clip_long_half", "clip_one_without",
                                                      "step_lr");

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        TreeSet<String> here = new TreeSet<>(OPTIMIZERS.keySet());
        here.addAll(OTHER);
        assertEquals(new TreeSet<>(Expected.cases("optim.json").keySet()), here);
    }

    @TestFactory
    List<DynamicTest> everyOptimizerTakesPyTorchsSteps() {
        List<DynamicTest> tests = new ArrayList<>();
        Expected.cases("optim.json").forEach((name, recorded) -> {
            if (!OPTIMIZERS.containsKey(name)) {
                return;
            }
            tests.add(DynamicTest.dynamicTest(name, () -> {
                List<Parameter> params = new ArrayList<>();
                for (Tensor start : Expected.tensors(recorded.get("params"))) {
                    params.add(new Parameter(start));
                }
                Optimizer optimizer = OPTIMIZERS.get(name).apply(params);
                List<Object> grads = Expected.list(recorded.get("grads"));
                List<Object> after = Expected.list(recorded.get("after"));
                for (int step = 0; step < grads.size(); step++) {
                    optimizer.zeroGrad();
                    List<Object> row = Expected.list(grads.get(step));
                    for (int i = 0; i < params.size(); i++) {
                        assertNull(params.get(i).grad(), "zeroGrad() must forget the gradient");
                        if (row.get(i) != null) {
                            give(params.get(i), Expected.tensor(row.get(i)));
                        }
                    }
                    optimizer.step();
                    List<Tensor> expected = Expected.tensors(after.get(step));
                    for (int i = 0; i < params.size(); i++) {
                        Expected.assertSame(expected.get(i), params.get(i), name + ": weight " + i + " after step "
                                                                            + (step + 1));
                    }
                }
            }));
        });
        return tests;
    }

    @TestFactory
    List<DynamicTest> clippingScalesTheGradientsAsPyTorchDoes() {
        List<DynamicTest> tests = new ArrayList<>();
        Expected.cases("optim.json").forEach((name, recorded) -> {
            if (!name.startsWith("clip_")) {
                return;
            }
            tests.add(DynamicTest.dynamicTest(name, () -> {
                List<Object> grads = Expected.list(recorded.get("grads"));
                List<Object> after = Expected.list(recorded.get("after"));
                List<Parameter> params = new ArrayList<>();
                for (Object grad : grads) {
                    Parameter param = new Parameter(Tensor.zeros(grad == null ? new int[] {4}
                                                                              : Expected.tensor(grad).shape().sizes()));
                    if (grad != null) {
                        give(param, Expected.tensor(grad));
                    }
                    params.add(param);
                }
                float norm = Utils.clipGradNorm(params, ((Number) recorded.get("max_norm")).doubleValue());
                assertEquals(((Number) recorded.get("norm")).doubleValue(), norm, 1e-5 * norm, name + ": the length before clipping");
                for (int i = 0; i < params.size(); i++) {
                    if (after.get(i) == null) {
                        assertNull(params.get(i).grad());
                    } else {
                        Expected.assertSame(Expected.tensor(after.get(i)), params.get(i).grad(), name + ": gradient " + i);
                    }
                }
            }));
        });
        return tests;
    }

    @Test
    void stepLrFollowsPyTorch() {
        Map<String, Object> recorded = Expected.cases("optim.json").get("step_lr");
        Optimizer optimizer = new SGD(List.of(new Parameter(Tensor.zeros(2))), 0.1);
        StepLR schedule = new StepLR(optimizer, 3, 0.1);
        List<Object> lrs = Expected.list(recorded.get("lrs"));
        for (int epoch = 0; epoch < lrs.size(); epoch++) {
            schedule.step();
            double expected = ((Number) lrs.get(epoch)).doubleValue();
            if (Math.abs(optimizer.lr() - expected) > 1e-12 * expected) {
                fail("after epoch " + (epoch + 1) + " the learning rate is " + optimizer.lr() + ", PyTorch gives "
                     + expected);
            }
        }
    }

    /** PyTorch 2.10: with lr set by hand to 0.05 before the first step, StepLR(2, 0.5) gives 0.05, then 0.025. */
    @Test
    void stepLrKeepsARateSetByHand() {
        Optimizer optimizer = new SGD(List.of(new Parameter(Tensor.zeros(1))), 0.1);
        StepLR schedule = new StepLR(optimizer, 2, 0.5);
        optimizer.setLr(0.05);
        schedule.step();
        assertEquals(0.05, optimizer.lr());
        schedule.step();
        assertEquals(0.025, optimizer.lr());
    }

    /** PyTorch 2.10: an infinite weight stays infinite after a step of SGD, Adam and AdamW without weight decay. */
    @Test
    void noWeightDecayLeavesAnInfiniteWeightAlone() {
        for (int kind = 0; kind < 3; kind++) {
            Parameter w = new Parameter(Tensor.scalar(Float.POSITIVE_INFINITY));
            Optimizer optimizer = kind == 0 ? new SGD(List.of(w), 0.1) : kind == 1 ? new Adam(List.of(w), 0.1)
                : new AdamW(List.of(w), 0.1, 0.9, 0.999, 1e-8, 0.0);
            give(w, Tensor.scalar(1f));
            optimizer.step();
            assertEquals(Float.POSITIVE_INFINITY, w.item());
        }
        Parameter still = new Parameter(Tensor.scalar(Float.POSITIVE_INFINITY));
        give(still, Tensor.scalar(0f));
        new AdamW(List.of(still), 0.0).step();  // PyTorch 2.10: lr 0 with weight decay leaves inf as inf
        assertEquals(Float.POSITIVE_INFINITY, still.item());
        StepLR byDefault = new StepLR(new SGD(List.of(still), 1.0), 1);
        byDefault.step();
        assertEquals(1e-3, new Adam(List.of(new Parameter(Tensor.zeros(1)))).lr());
        assertEquals(1e-3, new AdamW(List.of(new Parameter(Tensor.zeros(1)))).lr());
    }

    @Test
    void settingsThatMakeNoSenseAreRefused() {
        List<Parameter> p = List.of(new Parameter(Tensor.zeros(1)));
        assertThrows(IllegalArgumentException.class, () -> new Adam(p, 0.01, 0.9, 0.999, -1.0, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new Adam(p, 0.01, 0.9, 0.999, 1e-8, -1.0));
        assertThrows(IllegalArgumentException.class, () -> new Adam(p, 0.01, 1.0, 0.999, 1e-8, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new AdamW(p, -0.01));
        assertThrows(IllegalArgumentException.class, () -> new SGD(p, 0.01, -1.0, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new SGD(p, 0.01, -1.0));
        assertThrows(IllegalArgumentException.class, () -> new SGD(p, 0.01, 0.0, -1.0));
        assertThrows(IllegalArgumentException.class, () -> new SGD(p, 0.01).setLr(-1.0));
        assertThrows(IllegalArgumentException.class, () -> new SGD(p, 0.01).setLr(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> new SGD(List.of(), 0.01));
        Parameter twice = new Parameter(Tensor.zeros(1));
        assertThrows(IllegalArgumentException.class, () -> new SGD(List.of(twice, twice), 0.01));
        assertThrows(IllegalArgumentException.class, () -> new Adam(List.of(twice, twice), 0.01));
        assertThrows(IllegalArgumentException.class, () -> new StepLR(new SGD(p, 0.01), 0, 0.1));
        assertThrows(IllegalArgumentException.class, () -> new StepLR(null, 3, 0.1));
        assertThrows(IllegalArgumentException.class, () -> new StepLR(new SGD(p, 0.01), 3, -0.5));
        assertEquals(1e-3, new SGD(p).lr(), "PyTorch's default");
    }

    /** Gives a weight this gradient: the loss "sum of weight * gradient" has exactly that gradient. */
    static void give(Parameter param, Tensor gradient) {
        param.mul(gradient).sum().backward();
    }
}
