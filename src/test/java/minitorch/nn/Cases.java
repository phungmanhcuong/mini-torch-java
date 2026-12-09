package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.Function;
import java.util.function.Supplier;

import minitorch.Expected;
import minitorch.Tensor;

import org.junit.jupiter.api.DynamicTest;

/**
 * The cases of one file of src/test/resources/nn/, each checked twice: against what PyTorch gave (the result, the
 * gradient of every input and weight, the weights and buffers afterwards), and against finite differences
 * ({@link GradCheck}).
 */
final class Cases {
    /** How a case is run: from its inputs (the ones with a gradient first, then the fixed ones) to its result. */
    interface Call {
        Tensor apply(List<Tensor> inputs);
    }

    /** A layer (or null, for a plain function) and how the case calls it. */
    record Setup(Module module, Call call) {
    }

    private final String file;
    private final Map<String, Function<Map<String, Object>, Setup>> made = new LinkedHashMap<>();
    private final Set<String> noDifferences = new HashSet<>();
    private final Set<String> zeroByMath = new HashSet<>();

    Cases(String file) {
        this.file = file;
    }

    /** A case that needs something from the recorded file (class numbers, a setting) to be set up. */
    Cases add(String name, Function<Map<String, Object>, Setup> setup) {
        made.put(name, setup);
        return this;
    }

    /** A plain function of the inputs. */
    Cases function(String name, Call call) {
        return add(name, recorded -> new Setup(null, call));
    }

    /** A layer called with the first input. */
    Cases layer(String name, Supplier<Module> make) {
        return add(name, recorded -> {
            Module module = make.get();
            return new Setup(module, in -> module.forward(in.get(0)));
        });
    }

    /** A layer called in its own way. */
    <M extends Module> Cases layer(String name, Supplier<M> make, Function<M, Call> call) {
        return add(name, recorded -> {
            M module = make.get();
            return new Setup(module, call.apply(module));
        });
    }

    /**
     * Cases that are compared with PyTorch only: the input sits on a corner, where a slope jumps and differences
     * mean nothing, or the case draws random numbers.
     */
    Cases withoutDifferences(String... names) {
        noDifferences.addAll(List.of(names));
        return this;
    }

    /**
     * Gradients that are exactly 0 by math, written "case: weight name", where PyTorch and this library both give
     * only rounding noise.
     */
    Cases zeroByMath(String... caseAndWeight) {
        zeroByMath.addAll(List.of(caseAndWeight));
        return this;
    }

    void assertComplete() {
        assertEquals(new TreeSet<>(Fixtures.cases(file).keySet()), new TreeSet<>(made.keySet()),
                     "the file " + file + " and the test hold the same cases");
        Set<String> unknown = new TreeSet<>(noDifferences);
        unknown.removeAll(made.keySet());
        assertEquals(Set.of(), unknown, "cases named in withoutDifferences that do not exist");
    }

    List<DynamicTest> tests() {
        List<DynamicTest> tests = new ArrayList<>();
        Fixtures.cases(file).forEach((name, recorded) -> {
            tests.add(DynamicTest.dynamicTest(name + " against PyTorch", () -> againstPyTorch(name, recorded)));
            if (!noDifferences.contains(name)) {
                tests.add(DynamicTest.dynamicTest(name + " against differences", () -> differences(name, recorded)));
            }
        });
        return tests;
    }

    private Setup setup(String name, Map<String, Object> recorded) {
        Setup setup = made.get(name).apply(recorded);
        if (setup.module() != null) {
            Map<String, Tensor> state = tensors(recorded.get("state"));
            assertEquals(new ArrayList<>(state.keySet()), new ArrayList<>(setup.module().stateDict().keySet()),
                         name + ": the names of the weights and buffers, in order");
            setup.module().loadStateDict(state);
        }
        return setup;
    }

    private static List<Tensor> inputs(Map<String, Object> recorded) {
        List<Tensor> inputs = Expected.tensors(recorded.get("inputs"));
        inputs.forEach(input -> input.requiresGrad(true));
        inputs.addAll(Expected.tensors(recorded.get("fixed")));
        return inputs;
    }

    private void againstPyTorch(String name, Map<String, Object> recorded) {
        Setup setup = setup(name, recorded);
        List<Tensor> inputs = inputs(recorded);
        Tensor out = setup.call().apply(inputs);
        Expected.assertSame(Expected.tensor(recorded.get("out")), out, name + ": result");
        out.mul(Expected.tensor(recorded.get("weights"))).sum().backward();
        List<Tensor> grads = Expected.tensors(recorded.get("grads"));
        for (int i = 0; i < grads.size(); i++) {
            Tensor grad = inputs.get(i).grad() == null ? Tensor.zeros(inputs.get(i).shape()) : inputs.get(i).grad();
            Expected.assertSame(grads.get(i), grad, name + ": gradient of input " + i);
        }
        if (setup.module() == null) {
            return;
        }
        Map<String, Tensor> paramGrads = tensors(recorded.get("param_grads"));
        List<String> names = new ArrayList<>();
        for (Map.Entry<String, Parameter> entry : setup.module().namedParameters()) {
            names.add(entry.getKey());
            String what = name + ": gradient of " + entry.getKey();
            Parameter weight = entry.getValue();
            Tensor grad = weight.grad() == null ? Tensor.zeros(weight.shape()) : weight.grad();
            if (zeroByMath.contains(name + ": " + entry.getKey())) {
                Expected.assertBothNearZero(paramGrads.get(entry.getKey()), grad, what, 1e-4);
            } else {
                Expected.assertSame(paramGrads.get(entry.getKey()), grad, what);
            }
        }
        assertEquals(new ArrayList<>(paramGrads.keySet()), names, name + ": the names of the weights");
        Map<String, Tensor> after = tensors(recorded.get("state_after"));
        setup.module().stateDict().forEach((key, value) ->
            Expected.assertSame(after.get(key), value, name + ": " + key + " afterwards"));
    }

    private void differences(String name, Map<String, Object> recorded) {
        Setup setup = setup(name, recorded);
        List<Tensor> inputs = inputs(recorded);
        List<Tensor> leaves = new ArrayList<>(inputs.subList(0, Expected.list(recorded.get("inputs")).size()));
        if (setup.module() != null) {
            leaves.addAll(setup.module().parameters());
        }
        GradCheck.check(name, leaves, () -> setup.call().apply(inputs), Expected.tensor(recorded.get("weights")));
    }

    private static Map<String, Tensor> tensors(Object boxes) {
        Map<String, Tensor> all = new LinkedHashMap<>();
        Expected.map(boxes).forEach((key, boxed) -> all.put(key, Expected.tensor(boxed)));
        return all;
    }
}
