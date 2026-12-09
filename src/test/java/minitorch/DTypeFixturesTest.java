package minitorch;

import java.util.List;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * Every operation the library had before number types, on 64-bit floats, 32-bit floats, whole numbers, true/false
 * and mixed kinds, against real PyTorch: fixtures/tensor/dtypes.json, written by tools/record_tensor_fixtures.py.
 */
class DTypeFixturesTest {
    private static final Fixtures.Cases CASES = new Fixtures.Cases();

    static {
        for (String name : List.of("add", "add_broadcast", "add_int64_float32", "add_float32_float64",
                                   "add_bool_float32", "add_int64_int64", "add_bool_int64", "add_bool_bool")) {
            CASES.two(name, Tensor::add);
        }
        for (String name : List.of("sub_broadcast", "sub_float64_float32", "sub_int64_int64")) {
            CASES.two(name, Tensor::sub);
        }
        for (String name : List.of("mul_broadcast", "mul_int64_float64", "mul_int64_int64", "mul_bool_bool")) {
            CASES.two(name, Tensor::mul);
        }
        for (String name : List.of("div_broadcast", "div_float32_int64", "div_int64_int64")) {
            CASES.two(name, Tensor::div);
        }
        CASES.one("add_number", a -> a.add(1.5));
        CASES.one("sub_number", a -> a.sub(0.25));
        CASES.one("mul_number", a -> a.mul(-2.5));
        CASES.one("div_number", a -> a.div(4.0));
        CASES.one("add_whole_number", a -> a.add(2));
        CASES.one("neg", Tensor::neg);
        CASES.one("pow_3", a -> a.pow(3));
        CASES.one("pow_half", a -> a.pow(0.5));
        CASES.one("pow_0", a -> a.pow(0.0));
        CASES.one("exp", Tensor::exp);
        CASES.one("log", Tensor::log);
        CASES.one("sqrt", Tensor::sqrt);
        CASES.one("abs", Tensor::abs);
        CASES.one("relu", Tensor::relu);
        CASES.one("tanh", Tensor::tanh);
        CASES.one("sigmoid", Tensor::sigmoid);
        CASES.one("silu", Tensor::silu);
        for (String name : List.of("matmul_2d", "matmul_batch_right_2d", "matmul_broadcast_batch", "matmul_1d_2d",
                                   "matmul_2d_1d", "matmul_1d_1d", "int64_matmul")) {
            CASES.two(name, Tensor::matmul);
        }
        CASES.one("matmul_same_twice", a -> a.matmul(a));
        CASES.two("matmul_float32_to_float64", (a, b) -> a.to(DType.FLOAT64).matmul(b));
        CASES.one("reshape", a -> a.reshape(3, 4));
        CASES.one("flatten_1", a -> a.flatten(1));
        CASES.one("unsqueeze_1", a -> a.unsqueeze(1));
        CASES.one("squeeze", a -> a.squeeze(1));
        CASES.one("transpose", a -> a.transpose(0, 1));
        CASES.one("permute", a -> a.permute(2, 0, 1));
        CASES.one("slice", a -> a.slice(1, 1, 3));
        CASES.one("index_select", a -> a.indexSelect(1, new int[] {2, 2, 0}));
        CASES.one("index_select_one_number", a -> a.indexSelect(0, new int[] {0}));
        CASES.list("cat", in -> Torch.cat(in, 1));
        CASES.list("stack", in -> Torch.stack(in, 1));
        CASES.one("sum_all", Tensor::sum);
        CASES.one("sum_dim", a -> a.sum(1));
        CASES.one("sum_dim_keep", a -> a.sum(0, true));
        CASES.one("mean_all", Tensor::mean);
        CASES.one("mean_dim", a -> a.mean(-1));
        CASES.one("max_all", Tensor::max);
        CASES.one("max_all_ties", Tensor::max);
        CASES.one("max_dim", a -> a.max(1));
        CASES.one("max_dim_keep", a -> a.max(0, true));
        CASES.one("softmax", a -> a.softmax(-1));
        CASES.one("softmax_mid", a -> a.softmax(1));
        CASES.one("log_softmax", a -> a.logSoftmax(-1));
        CASES.one("log_softmax_mid", a -> a.logSoftmax(1));
        CASES.list("chain", in -> in.get(0).matmul(in.get(1)).tanh().mul(in.get(2))
            .add(in.get(0).sum(1, true)).exp().mean(0, false));
        CASES.one("to_float64", a -> a.to(DType.FLOAT64).mul(3));
        CASES.one("to_float32", a -> a.to(DType.FLOAT32).mul(3));
        CASES.one("to_int64", a -> a.to(DType.INT64));
        CASES.one("to_bool", a -> a.to(DType.BOOL));
        CASES.one("int64_to_float32", a -> a.to(DType.FLOAT32));
        CASES.one("bool_to_int64", a -> a.to(DType.INT64));
        CASES.one("int64_to_bool", a -> a.to(DType.BOOL));
        CASES.one("int64_add_whole", a -> a.add(2));
        CASES.one("int64_add_fraction", a -> a.add(2.5));
        CASES.one("int64_sub_whole", a -> a.sub(2));
        CASES.one("int64_mul_whole", a -> a.mul(3));
        CASES.one("int64_mul_fraction", a -> a.mul(0.5));
        CASES.one("int64_div_number", a -> a.div(2));
        CASES.one("bool_add_whole", a -> a.add(1));
        CASES.one("bool_mul_fraction", a -> a.mul(2.5));
        CASES.one("int64_pow_whole", a -> a.pow(2));
        CASES.one("int64_pow_fraction", a -> a.pow(2.0));
        CASES.one("bool_pow_whole", a -> a.pow(2));
        CASES.one("int64_neg", Tensor::neg);
        CASES.one("int64_abs", Tensor::abs);
        CASES.one("int64_relu", Tensor::relu);
        CASES.one("int64_exp", Tensor::exp);
        CASES.one("int64_log", Tensor::log);
        CASES.one("bool_sqrt", Tensor::sqrt);
        CASES.one("int64_tanh", Tensor::tanh);
        CASES.one("bool_sigmoid", Tensor::sigmoid);
        CASES.one("int64_sum", Tensor::sum);
        CASES.one("bool_sum", Tensor::sum);
        CASES.one("int64_sum_dim", a -> a.sum(1));
        CASES.one("bool_sum_dim_keep", a -> a.sum(0, true));
        CASES.one("bool_max", Tensor::max);
        CASES.one("int64_max", Tensor::max);
        CASES.one("int64_max_dim", a -> a.max(1));
        for (String name : List.of("cat_int64_float32", "cat_bool_int64", "cat_bool_bool")) {
            CASES.list(name, in -> Torch.cat(in, 0));
        }
        CASES.list("cat_float32_float64", in -> Torch.cat(in, 1));
        CASES.one("int64_reshape", a -> a.reshape(3, 2));
        CASES.one("bool_permute", a -> a.permute(1, 0));
        CASES.one("int64_slice", a -> a.slice(1, 1, 3));
        CASES.one("int64_index_select", a -> a.indexSelect(0, new int[] {1, 1, 0}));
        CASES.one("argmax_int64", a -> Torch.tensor(a.argmax(1)));
        CASES.one("argmax_float64", a -> Torch.tensor(a.argmax(1)));
        CASES.one("argmax_all_float64", a -> Torch.scalar(a.argmax(), DType.INT64));
    }

    @TestFactory
    List<DynamicTest> everyCaseGivesWhatPyTorchGives() {
        return Fixtures.tests("tensor/dtypes.json", CASES);
    }
}
