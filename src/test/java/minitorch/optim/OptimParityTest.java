package minitorch.optim;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.nn.Parameter;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/**
 * Every optimizer on one small problem against real PyTorch (parity/optim/optimizers.json): Java finds its own
 * gradients and must have PyTorch's weights after each of the 12 steps, and PyTorch's state at the end. Also
 * groups of weights with their own settings, and stopping and resuming.
 */
class OptimParityTest {
    private static final Map<String, Function<Parity.Problem, Optimizer>> OPTIMIZERS = new LinkedHashMap<>();

    static {
        OPTIMIZERS.put("sgd", p -> new SGD(p.both(), 0.1));
        OPTIMIZERS.put("sgd_momentum", p -> new SGD(p.both(), 0.05, 0.9));
        OPTIMIZERS.put("sgd_dampening", p -> new SGD(p.both(), 0.05, 0.9, 0.3, 0.0, false));
        OPTIMIZERS.put("sgd_nesterov", p -> new SGD(p.both(), 0.05, 0.9, 0.0, 0.0, true));
        OPTIMIZERS.put("sgd_nesterov_decay", p -> new SGD(p.both(), 0.05, 0.8, 0.0, 0.05, true));
        OPTIMIZERS.put("sgd_maximize", p -> {
            Optimizer optimizer = new SGD(p.both(), 0.01, 0.5);
            optimizer.paramGroups().get(0).set(Optimizer.MAXIMIZE, true);
            return optimizer;
        });
        OPTIMIZERS.put("sgd_groups", p -> {
            Optimizer optimizer = new SGD(List.of(p.w), 0.05, 0.9);
            optimizer.addParamGroup(List.of(p.b), Map.of("lr", 0.2, "momentum", 0.0));
            return optimizer;
        });
        OPTIMIZERS.put("sgd_zeros_kept", p -> new SGD(p.both(), 0.05, 0.9));
        OPTIMIZERS.put("adam", p -> new Adam(p.both(), 0.05));
        OPTIMIZERS.put("adam_amsgrad", p -> new Adam(p.both(), 0.1, 0.9, 0.999, 1e-8, 0.0, true));
        OPTIMIZERS.put("adam_amsgrad_decay", p -> new Adam(p.both(), 0.1, 0.8, 0.9, 1e-8, 0.1, true));
        OPTIMIZERS.put("adam_maximize", p -> {
            Optimizer optimizer = new Adam(p.both(), 0.02);
            optimizer.paramGroups().get(0).set(Optimizer.MAXIMIZE, true);
            return optimizer;
        });
        OPTIMIZERS.put("adam_groups", p -> {
            Optimizer optimizer = new Adam(List.of(p.w), 0.05);
            optimizer.paramGroups().get(0).set("beta1", 0.5);
            optimizer.paramGroups().get(0).set("beta2", 0.9);
            optimizer.addParamGroup(List.of(p.b), Map.of("lr", 0.01, "weight_decay", 0.2, "eps", 1e-3));
            return optimizer;
        });
        OPTIMIZERS.put("adamw", p -> new AdamW(p.both(), 0.05));
        OPTIMIZERS.put("adamw_amsgrad", p -> new AdamW(p.both(), 0.1, 0.9, 0.999, 1e-8, 0.2, true));
        OPTIMIZERS.put("adamw_groups", p -> {
            Optimizer optimizer = new AdamW(List.of(p.w), 0.05, 0.9, 0.999, 1e-8, 0.3);
            optimizer.paramGroups().get(0).set("weight_decay", 0.0);
            optimizer.addParamGroup(List.of(p.b), Map.of("lr", 0.2));
            return optimizer;
        });
        OPTIMIZERS.put("rmsprop", p -> new RMSprop(p.both(), 0.05));
        OPTIMIZERS.put("rmsprop_momentum", p -> new RMSprop(p.both(), 0.02, 0.9, 1e-8, 0.0, 0.8, false));
        OPTIMIZERS.put("rmsprop_centered", p -> new RMSprop(p.both(), 0.05, 0.99, 1e-8, 0.05, 0.0, true));
        OPTIMIZERS.put("rmsprop_centered_momentum", p -> new RMSprop(p.both(), 0.02, 0.99, 1e-6, 0.0, 0.5, true));
        OPTIMIZERS.put("adagrad", p -> new Adagrad(p.both(), 0.3));
        OPTIMIZERS.put("adagrad_settings", p -> new Adagrad(p.both(), 0.3, 0.1, 0.05, 0.5, 1e-6));
        OPTIMIZERS.put("adadelta", p -> new Adadelta(p.both()));
        OPTIMIZERS.put("adadelta_settings", p -> new Adadelta(p.both(), 5.0, 0.8, 1e-4, 0.05));
        OPTIMIZERS.put("adamax", p -> new Adamax(p.both(), 0.1));
        OPTIMIZERS.put("adamax_settings", p -> new Adamax(p.both(), 0.1, 0.8, 0.95, 1e-6, 0.1));
        OPTIMIZERS.put("nadam", p -> new NAdam(p.both(), 0.1));
        OPTIMIZERS.put("nadam_settings", p -> new NAdam(p.both(), 0.1, 0.8, 0.95, 1e-6, 0.1, 0.05, false));
        OPTIMIZERS.put("nadam_decoupled", p -> new NAdam(p.both(), 0.1, 0.9, 0.999, 1e-8, 0.1, 4e-3, true));
        OPTIMIZERS.put("radam", p -> new RAdam(p.both(), 0.05));
        OPTIMIZERS.put("radam_settings", p -> new RAdam(p.both(), 0.05, 0.8, 0.9, 1e-6, 0.1, false));
        OPTIMIZERS.put("radam_decoupled", p -> new RAdam(p.both(), 0.05, 0.9, 0.999, 1e-8, 0.1, true));
        OPTIMIZERS.put("rmsprop_groups", p -> {
            Optimizer optimizer = new RMSprop(List.of(p.w), 0.05);
            optimizer.addParamGroup(List.of(p.b), Map.of("lr", 0.1, "centered", true));
            return optimizer;
        });
    }

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        assertEquals(Parity.cases("optimizers.json").keySet(), OPTIMIZERS.keySet());
    }

    @TestFactory
    List<DynamicTest> everyOptimizerFollowsPyTorchStepByStep() {
        List<DynamicTest> tests = new ArrayList<>();
        Parity.cases("optimizers.json").forEach((name, recorded) -> tests.add(DynamicTest.dynamicTest(name, () -> {
            Parity.Problem problem = new Parity.Problem();
            Optimizer optimizer = OPTIMIZERS.get(name).apply(problem);
            List<Object> after = Expected.list(recorded.get("after"));
            List<Object> losses = Expected.list(recorded.get("losses"));
            for (int step = 0; step < problem.steps; step++) {
                optimizer.zeroGrad(!name.equals("sgd_zeros_kept"));
                Tensor loss = problem.loss();
                loss.backward();
                optimizer.step();
                double expected = Parity.number(losses.get(step));
                assertEquals(expected, loss.item(), 1e-5 * Math.max(1.0, Math.abs(expected)),
                             name + ": the loss at step " + (step + 1));
                problem.assertWeights(after.get(step), name + " after step " + (step + 1));
            }
            assertStateIsPyTorchs(name, optimizer, recorded);
        })));
        return tests;
    }

    /** The saved state has PyTorch's names and numbers; every Java setting is one PyTorch has, with its value. */
    private static void assertStateIsPyTorchs(String name, Optimizer optimizer, Map<String, Object> recorded) {
        Map<String, Object> saved = optimizer.stateDict();
        List<Object> states = Expected.list(saved.get("state"));
        List<Object> expectedStates = Expected.list(recorded.get("state"));
        for (int p = 0; p < states.size(); p++) {
            Map<String, Object> state = Expected.map(states.get(p));
            Map<String, Object> expected = Expected.map(expectedStates.get(p));
            assertEquals(expected.keySet(), state.keySet(), name + ": the names in the state of weight " + p);
            for (Map.Entry<String, Object> entry : expected.entrySet()) {
                String what = name + ": " + entry.getKey() + " of weight " + p;
                if (entry.getValue() instanceof Number number) {
                    assertEquals(number.doubleValue(), Parity.number(state.get(entry.getKey())), 1e-6, what);
                } else {
                    Expected.assertSame(Expected.tensor(entry.getValue()), (Tensor) state.get(entry.getKey()), what);
                }
            }
        }
        List<Object> groups = Expected.list(saved.get("param_groups"));
        List<Object> expectedGroups = Expected.list(recorded.get("param_groups"));
        assertEquals(expectedGroups.size(), groups.size());
        long position = 0;
        for (int g = 0; g < groups.size(); g++) {
            Map<String, Object> expected = Expected.map(expectedGroups.get(g));
            for (Map.Entry<String, Object> entry : Expected.map(groups.get(g)).entrySet()) {
                String what = name + ": the setting " + entry.getKey() + " of group " + g;
                if (entry.getKey().equals("params")) {
                    for (Object index : Expected.list(entry.getValue())) {
                        assertEquals(position++, index);
                    }
                } else if (entry.getValue() instanceof Boolean) {
                    assertEquals(expected.get(entry.getKey()), entry.getValue(), what);
                } else {
                    assertTrue(expected.containsKey(entry.getKey()), what + " is not one of PyTorch's");
                    assertEquals(Parity.number(expected.get(entry.getKey())), Parity.number(entry.getValue()), what);
                }
            }
        }
    }

    /** Stopping after 5 steps, saving, and going on in a new optimizer gives exactly the weights of an unbroken run. */
    @TestFactory
    List<DynamicTest> aSavedOptimizerGoesOnWhereItStopped() {
        List<DynamicTest> tests = new ArrayList<>();
        OPTIMIZERS.forEach((name, make) -> tests.add(DynamicTest.dynamicTest(name, () -> {
            Parity.Problem unbroken = new Parity.Problem();
            run(unbroken, make.apply(unbroken), unbroken.steps);
            Parity.Problem first = new Parity.Problem();
            Optimizer stopped = make.apply(first);
            run(first, stopped, 5);
            Parity.Problem second = new Parity.Problem();
            System.arraycopy(first.w.data(), 0, second.w.data(), 0, 3);
            second.b.data()[0] = first.b.data()[0];
            Optimizer resumed = make.apply(second);
            resumed.loadStateDict(stopped.stateDict());
            run(second, resumed, unbroken.steps - 5);
            assertArrayEquals(unbroken.w.data(), second.w.data(), name);
            assertArrayEquals(unbroken.b.data(), second.b.data(), name);
        })));
        return tests;
    }

    private static void run(Parity.Problem problem, Optimizer optimizer, int steps) {
        for (int step = 0; step < steps; step++) {
            optimizer.zeroGrad();
            problem.loss().backward();
            optimizer.step();
        }
    }

    @Test
    void groupsHaveTheirOwnSettings() {
        Parameter a = new Parameter(Tensor.zeros(2));
        Parameter b = new Parameter(Tensor.zeros(3));
        Optimizer optimizer = new SGD(List.of(a), 0.1, 0.9);
        assertEquals(1, optimizer.paramGroups().size());
        ParamGroup added = optimizer.addParamGroup(List.of(b), Map.of("lr", 0.5, "nesterov", true));
        assertEquals(List.of(a, b), optimizer.parameters);
        assertEquals(0.5, added.lr());
        assertEquals(0.9, added.get("momentum"), "what is not named comes from the optimizer");
        assertTrue(added.flag("nesterov"));
        assertTrue(added.has("dampening"));
        assertEquals(List.of(b), added.parameters());
        assertEquals(0.1, optimizer.lr(), "the first group's");
        added.setLr(0.25);
        assertEquals(0.1, optimizer.lr());
        optimizer.paramGroups().get(0).setLr(0.2);
        assertEquals(0.2, optimizer.lr());
        optimizer.setLr(0.3);
        assertEquals(0.3, added.lr(), "setLr sets every group");
        added.set("initial_lr", 0.5);
        assertEquals(0.5, added.options().get("initial_lr"));
        ParamGroup plain = optimizer.addParamGroup(List.of(new Parameter(Tensor.zeros(1))));
        assertEquals(0.1, plain.lr(), "a new group starts from the rate the optimizer was made with, as in PyTorch");
    }

    @Test
    void wrongGroupsAndSettingsAreRefused() {
        Parameter a = new Parameter(Tensor.zeros(2));
        Optimizer optimizer = new SGD(List.of(a), 0.1);
        ParamGroup group = optimizer.paramGroups().get(0);
        assertThrows(IllegalArgumentException.class, () -> optimizer.addParamGroup(List.of(a)), "in a group already");
        List<Parameter> other = List.of(new Parameter(Tensor.zeros(1)));
        assertThrows(IllegalArgumentException.class, () -> optimizer.addParamGroup(other, Map.of("beta1", 0.5)));
        assertThrows(IllegalArgumentException.class, () -> optimizer.addParamGroup(other, Map.of("lr", "big")));
        assertThrows(IllegalArgumentException.class, () -> optimizer.addParamGroup(other, Map.of("lr", -1.0)));
        assertThrows(IllegalArgumentException.class, () -> group.get("beta1"));
        assertThrows(IllegalArgumentException.class, () -> group.get("nesterov"));
        assertThrows(IllegalArgumentException.class, () -> group.flag("momentum"));
        assertThrows(IllegalArgumentException.class, () -> group.setLr(Double.NaN));
        assertThrows(UnsupportedOperationException.class, () -> optimizer.paramGroups().clear());
        assertThrows(IllegalArgumentException.class, () -> new SGD(List.of(a), 0.1, 0.0, 0.0, 0.0, true));
        assertThrows(IllegalArgumentException.class, () -> new SGD(List.of(a), 0.1, 0.9, 0.1, 0.0, true));
    }

    /** PyTorch's default rates, and the settings each one refuses. */
    @Test
    void theNewOptimizersHavePyTorchsDefaultsAndRefuseWrongSettings() {
        List<Parameter> p = List.of(new Parameter(Tensor.zeros(1)));
        assertEquals(1e-2, new RMSprop(p).lr());
        assertEquals(1e-2, new Adagrad(p).lr());
        assertEquals(1.0, new Adadelta(p).lr());
        assertEquals(2e-3, new Adamax(p).lr());
        assertEquals(2e-3, new NAdam(p).lr());
        assertEquals(1e-3, new RAdam(p).lr());
        assertEquals(4e-3, new NAdam(p).paramGroups().get(0).get("momentum_decay"));
        assertEquals(1e-10, new Adagrad(p).paramGroups().get(0).get("eps"));
        assertThrows(IllegalArgumentException.class, () -> new RMSprop(p, 0.1, -0.5, 1e-8, 0.0, 0.0, false));
        assertThrows(IllegalArgumentException.class, () -> new RMSprop(p, 0.1, 0.9, 1e-8, 0.0, -1.0, false));
        assertThrows(IllegalArgumentException.class, () -> new Adagrad(p, 0.1, -1.0, 0.0, 0.0, 1e-10));
        assertThrows(IllegalArgumentException.class, () -> new Adagrad(p, 0.1, 0.0, 0.0, -1.0, 1e-10));
        assertThrows(IllegalArgumentException.class, () -> new Adadelta(p, 1.0, 1.5, 1e-6, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new Adadelta(p, 1.0, 0.9, -1e-6, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new Adamax(p, 0.1, 1.0, 0.999, 1e-8, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new Adamax(p, 0.1, 0.9, 0.999, 1e-8, -1.0));
        assertThrows(IllegalArgumentException.class, () -> new NAdam(p, 0.1, 0.9, 0.999, 1e-8, 0.0, -1.0, false));
        assertThrows(IllegalArgumentException.class, () -> new RAdam(p, 0.1, 0.9, 1.0, 1e-8, 0.0, false));
        assertThrows(IllegalArgumentException.class, () -> new RAdam(p, -0.1));
    }

    @Test
    void zeroGradCanKeepZeros() {
        Parameter used = new Parameter(Tensor.zeros(2));
        Parameter unused = new Parameter(Tensor.zeros(2));
        Optimizer optimizer = new SGD(List.of(used, unused), 0.1);
        used.sum().backward();
        optimizer.zeroGrad(false);
        assertNotNull(used.grad(), "PyTorch: zero_grad(set_to_none=False) keeps the gradient tensor");
        assertArrayEquals(new float[] {0f, 0f}, used.grad().data());
        assertNull(unused.grad(), "PyTorch: a weight without a gradient stays without");
        optimizer.zeroGrad();
        assertNull(used.grad());
    }

    @Test
    void aStateThatDoesNotFitIsRefused() {
        Parameter a = new Parameter(Tensor.zeros(2));
        Optimizer optimizer = new SGD(List.of(a), 0.1, 0.9);
        a.sum().backward();
        optimizer.step();
        Map<String, Object> saved = optimizer.stateDict();
        Optimizer twoGroups = new SGD(List.of(new Parameter(Tensor.zeros(2))), 0.1, 0.9);
        twoGroups.addParamGroup(List.of(new Parameter(Tensor.zeros(2))));
        assertThrows(IllegalArgumentException.class, () -> twoGroups.loadStateDict(saved));
        Optimizer twoWeights = new SGD(List.of(new Parameter(Tensor.zeros(2)), new Parameter(Tensor.zeros(2))), 0.1);
        assertThrows(IllegalArgumentException.class, () -> twoWeights.loadStateDict(saved));
        Optimizer otherShape = new SGD(List.of(new Parameter(Tensor.zeros(3))), 0.1, 0.9);
        assertThrows(IllegalArgumentException.class, () -> otherShape.loadStateDict(saved));
        assertThrows(IllegalArgumentException.class, () -> optimizer.loadStateDict(Map.of("state", List.of())));
        assertThrows(IllegalArgumentException.class, () -> optimizer.loadStateDict(Map.of("state", 1, "param_groups", 2)));
        Map<String, Object> wrongCount = new LinkedHashMap<>(saved);
        wrongCount.put("param_groups", List.of(Map.of("lr", 0.1, "params", List.of(0L, 1L))));
        assertThrows(IllegalArgumentException.class, () -> optimizer.loadStateDict(wrongCount));
        // a fresh optimizer's state has an empty map per weight, and loading it forgets what was remembered
        optimizer.loadStateDict(new SGD(List.of(new Parameter(Tensor.zeros(2))), 0.7, 0.9).stateDict());
        assertEquals(0.7, optimizer.lr(), "the saved settings replace the current ones, as in PyTorch");
        assertEquals(Map.of(), Expected.list(optimizer.stateDict().get("state")).get(0));
        // the saved tensors are copies: changing them does not change the optimizer
        optimizer.zeroGrad();
        a.sum().backward();
        optimizer.step();
        Tensor copy = (Tensor) Expected.map(Expected.list(optimizer.stateDict().get("state")).get(0)).get("momentum_buffer");
        copy.data()[0] = 99f;
        Tensor again = (Tensor) Expected.map(Expected.list(optimizer.stateDict().get("state")).get(0)).get("momentum_buffer");
        assertEquals(1f, again.data()[0]);
    }
}
