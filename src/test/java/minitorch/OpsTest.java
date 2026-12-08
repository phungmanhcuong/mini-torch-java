package minitorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/**
 * Every operation against real PyTorch: expected/ops.json holds, for each case, the inputs, PyTorch's result and
 * PyTorch's gradients. A second check uses no PyTorch at all: each gradient is compared with what a small nudge of
 * the input does to the loss.
 */
class OpsTest {
    /** The same calculations as in tools/record_expected.py, under the same names. */
    private static final Map<String, Function<List<Tensor>, Tensor>> OPERATIONS = new LinkedHashMap<>();
    /** The cases whose result is whole numbers (places), not a tensor. */
    private static final Map<String, Function<Tensor, int[]>> PLACES = new LinkedHashMap<>();
    /** Cases with a corner or a cliff exactly where the inputs are: a nudge cannot measure their slope. */
    private static final Set<String> NO_NUDGE = Set.of("relu_at_zero", "abs_at_zero", "max_all_ties", "softmax_big",
                                                       "log_softmax_big", "sigmoid_big", "silu_big");

    private static void one(String name, Function<Tensor, Tensor> f) {
        OPERATIONS.put(name, in -> f.apply(in.get(0)));
    }

    private interface Two {
        Tensor apply(Tensor a, Tensor b);
    }

    private static void two(String name, Two f) {
        OPERATIONS.put(name, in -> f.apply(in.get(0), in.get(1)));
    }

    static {
        two("add", Tensor::add);
        two("add_broadcast_row", Tensor::add);
        two("add_broadcast_both", Tensor::add);
        two("add_one_number_tensor", Tensor::add);
        two("sub_broadcast", Tensor::sub);
        two("mul_broadcast", Tensor::mul);
        two("div_broadcast", Tensor::div);
        one("used_twice", a -> a.mul(a).add(a));
        one("add_number", a -> a.add(1.5f));
        one("sub_number", a -> a.sub(0.25f));
        one("mul_number", a -> a.mul(-2.5f));
        one("div_number", a -> a.div(4f));
        one("neg", Tensor::neg);
        one("pow_2", a -> a.pow(2f));
        one("pow_3", a -> a.pow(3f));
        one("pow_half", a -> a.pow(0.5f));
        one("pow_minus_1", a -> a.pow(-1f));
        one("pow_0_at_zero", a -> a.pow(0f));
        one("pow_1_at_zero", a -> a.pow(1f));
        one("pow_2_at_zero", a -> a.pow(2f));
        one("exp", Tensor::exp);
        one("log", Tensor::log);
        one("sqrt", Tensor::sqrt);
        one("abs", Tensor::abs);
        one("relu", Tensor::relu);
        one("relu_at_zero", Tensor::relu);
        one("abs_at_zero", Tensor::abs);
        one("tanh", Tensor::tanh);
        one("sigmoid", Tensor::sigmoid);
        one("sigmoid_big", Tensor::sigmoid);
        one("silu", Tensor::silu);
        one("silu_big", Tensor::silu);
        for (String name : List.of("matmul_2d", "matmul_batch", "matmul_batch_right_2d", "matmul_4d_right_2d",
                                   "matmul_broadcast_left", "matmul_broadcast_batch", "matmul_1d_1d", "matmul_2d_1d",
                                   "matmul_1d_2d", "matmul_1d_3d", "matmul_3d_1d", "matmul_no_columns",
                                   "matmul_no_columns_3d", "matmul_no_columns_batch")) {
            two(name, Tensor::matmul);
        }
        one("matmul_same_twice", a -> a.matmul(a));
        one("reshape", a -> a.reshape(3, 4));
        one("reshape_minus_1", a -> a.reshape(4, -1));
        one("flatten", Tensor::flatten);
        one("flatten_1", a -> a.flatten(1));
        one("unsqueeze_0", a -> a.unsqueeze(0));
        one("unsqueeze_1", a -> a.unsqueeze(1));
        one("unsqueeze_last", a -> a.unsqueeze(-1));
        one("squeeze", a -> a.squeeze(1));
        one("squeeze_nothing", a -> a.squeeze(0));
        one("transpose_2d", a -> a.transpose(0, 1));
        one("transpose_3d", a -> a.transpose(1, 2));
        one("transpose_negative", a -> a.transpose(-1, -3));
        one("t", Tensor::t);
        one("permute_3d", a -> a.permute(2, 0, 1));
        one("permute_4d", a -> a.permute(0, 3, 1, 2));
        one("slice_0", a -> a.slice(0, 1, 3));
        one("slice_1", a -> a.slice(1, 1, 4));
        one("slice_mid_3d", a -> a.slice(1, 2, 4));
        one("slice_last", a -> a.slice(-1, 0, 2));
        one("index_select_0", a -> a.indexSelect(0, new int[] {2, 0, 2}));
        one("index_select_1", a -> a.indexSelect(1, new int[] {1, 1, 0, 2}));
        one("index_select_mid_3d", a -> a.indexSelect(1, new int[] {2, 2}));
        OPERATIONS.put("cat_0", in -> Torch.cat(in, 0));
        OPERATIONS.put("cat_1", in -> Torch.cat(in, 1));
        OPERATIONS.put("cat_last_3d", in -> Torch.cat(in, -1));
        one("cat_same_twice", a -> Torch.cat(List.of(a, a), 0));
        OPERATIONS.put("stack_0", in -> Torch.stack(in, 0));
        OPERATIONS.put("stack_1", in -> Torch.stack(in, 1));
        OPERATIONS.put("stack_last", in -> Torch.stack(in, -1));
        one("sum_all", Tensor::sum);
        one("sum_0", a -> a.sum(0, false));
        one("sum_1_keep", a -> a.sum(1, true));
        one("sum_last_3d", a -> a.sum(-1, false));
        one("sum_mid_3d", a -> a.sum(1, false));
        one("mean_all", Tensor::mean);
        one("mean_0", a -> a.mean(0, false));
        one("mean_last_keep", a -> a.mean(-1, true));
        one("max_all", Tensor::max);
        one("max_all_ties", Tensor::max);
        one("max_1", a -> a.max(1, false));
        one("max_0_keep", a -> a.max(0, true));
        one("max_mid_3d", a -> a.max(1, false));
        one("softmax_last", a -> a.softmax(-1));
        one("softmax_0", a -> a.softmax(0));
        one("softmax_mid_3d", a -> a.softmax(1));
        one("softmax_big", a -> a.softmax(-1));
        one("log_softmax_last", a -> a.logSoftmax(-1));
        one("log_softmax_mid_3d", a -> a.logSoftmax(1));
        one("log_softmax_big", a -> a.logSoftmax(-1));
        one("one_number_sum_0", a -> a.sum(0));
        one("one_number_mean_last_keep", a -> a.mean(-1, true));
        one("one_number_max_0", a -> a.max(0));
        one("one_number_softmax", a -> a.softmax(0));
        one("one_number_log_softmax", a -> a.logSoftmax(-1));
        one("one_number_squeeze", a -> a.squeeze(0));
        one("one_number_t", Tensor::t);
        one("one_axis_t", Tensor::t);
        one("squeeze_all", Tensor::squeeze);
        one("sum_1", a -> a.sum(1));
        one("mean_1", a -> a.mean(1));
        OPERATIONS.put("chain", in -> in.get(0).matmul(in.get(1)).tanh().mul(in.get(2))
            .add(in.get(0).sum(1, true)).exp().mean(0, false));
        PLACES.put("argmax_all", a -> new int[] {a.argmax()});
        PLACES.put("argmax_last", a -> a.argmax(-1));
        PLACES.put("argmax_0", a -> a.argmax(0));
        PLACES.put("argmax_mid_3d", a -> a.argmax(1));
    }

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        Set<String> recorded = Expected.cases("ops.json").keySet();
        Set<String> here = new java.util.TreeSet<>(OPERATIONS.keySet());
        here.addAll(PLACES.keySet());
        assertEquals(new java.util.TreeSet<>(recorded), here);
    }

    @TestFactory
    List<DynamicTest> everyOperationGivesWhatPyTorchGives() {
        List<DynamicTest> tests = new ArrayList<>();
        Expected.cases("ops.json").forEach((name, recorded) -> tests.add(DynamicTest.dynamicTest(name, () -> {
            if (PLACES.containsKey(name)) {
                Tensor input = Expected.tensors(recorded.get("inputs")).get(0);
                assertArrayEquals(Expected.ints(recorded.get("ints")), PLACES.get(name).apply(input), name);
                return;
            }
            Function<List<Tensor>, Tensor> operation = OPERATIONS.get(name);
            if (operation == null) {
                fail("the test has no case named " + name);
            }
            List<Tensor> inputs = Expected.tensors(recorded.get("inputs"));
            inputs.forEach(input -> input.requiresGrad(true));
            Tensor out = operation.apply(inputs);
            Expected.assertSame(Expected.tensor(recorded.get("out")), out, name + ": result");
            out.mul(Expected.tensor(recorded.get("weights"))).sum().backward();
            List<Tensor> grads = Expected.tensors(recorded.get("grads"));
            for (int i = 0; i < inputs.size(); i++) {
                Expected.assertSame(grads.get(i), inputs.get(i).grad(), name + ": gradient of input " + i);
            }
        })));
        return tests;
    }

    /**
     * The check that needs no PyTorch: move one input number up and down by a little and see how the loss moves.
     * 32-bit numbers make this rough, so the gradient only has to agree within 2%.
     */
    @TestFactory
    List<DynamicTest> everyGradientAgreesWithANudge() {
        List<DynamicTest> tests = new ArrayList<>();
        Expected.cases("ops.json").forEach((name, recorded) -> {
            if (!OPERATIONS.containsKey(name) || NO_NUDGE.contains(name)) {
                return;
            }
            tests.add(DynamicTest.dynamicTest(name, () -> {
                Function<List<Tensor>, Tensor> operation = OPERATIONS.get(name);
                Tensor weights = Expected.tensor(recorded.get("weights"));
                List<Tensor> inputs = Expected.tensors(recorded.get("inputs"));
                inputs.forEach(input -> input.requiresGrad(true));
                operation.apply(inputs).mul(weights).sum().backward();
                float step = 1e-2f;
                for (int t = 0; t < inputs.size(); t++) {
                    float[] numbers = inputs.get(t).data();
                    for (int i = 0; i < numbers.length; i++) {
                        float kept = numbers[i];
                        numbers[i] = kept + step;
                        double up = loss(operation, inputs, weights);
                        numbers[i] = kept - step;
                        double down = loss(operation, inputs, weights);
                        numbers[i] = kept;
                        double nudged = (up - down) / (2.0 * step);
                        double found = inputs.get(t).grad().data()[i];
                        if (Math.abs(nudged - found) > 0.02 * Math.max(1.0, Math.abs(found))) {
                            fail(name + ": input " + t + ", number " + i + ": backward() says " + found
                                 + ", a nudge says " + nudged);
                        }
                    }
                }
            }));
        });
        return tests;
    }

    private static double loss(Function<List<Tensor>, Tensor> operation, List<Tensor> inputs, Tensor weights) {
        float[] out = operation.apply(inputs).data();
        double total = 0;
        for (int i = 0; i < out.length; i++) {
            total += (double) out[i] * weights.data()[i];
        }
        return total;
    }
}
