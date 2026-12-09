package minitorch;

import java.util.List;
import java.util.function.Consumer;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/** In-place operations against real PyTorch: fixtures/tensor/inplace.json, written by tools/record_tensor_fixtures.py. */
class InPlaceFixturesTest {
    private static final Fixtures.Cases CASES = new Fixtures.Cases();

    private static void onClone(String name, Consumer<Tensor> step) {
        CASES.one(name, a -> {
            Tensor y = a.clone();
            step.accept(y);
            return y;
        });
    }

    private static void onCloneWith(String name, java.util.function.BiConsumer<Tensor, Tensor> step) {
        CASES.two(name, (a, b) -> {
            Tensor y = a.clone();
            step.accept(y, b);
            return y;
        });
    }

    static {
        onCloneWith("add_", Tensor::add_);
        onClone("add_number", y -> y.add_(1.5));
        onCloneWith("sub_", Tensor::sub_);
        onCloneWith("mul_", Tensor::mul_);
        onClone("mul_number", y -> y.mul_(-2.0));
        onCloneWith("div_", Tensor::div_);
        onClone("div_number", y -> y.div_(4.0));
        onClone("pow_", y -> y.pow_(3.0));
        onClone("neg_", Tensor::neg_);
        onClone("abs_", Tensor::abs_);
        onClone("exp_", Tensor::exp_);
        onClone("log_", Tensor::log_);
        onClone("sqrt_", Tensor::sqrt_);
        onClone("relu_", Tensor::relu_);
        onClone("sigmoid_", Tensor::sigmoid_);
        onClone("tanh_", Tensor::tanh_);
        onClone("clamp_", y -> y.clamp_(-0.5, 0.5));
        onCloneWith("masked_fill_", (y, m) -> y.maskedFill_(m, 0.25));
        onCloneWith("chain", (y, b) -> y.mul_(2.0).add_(b).mul_(b).exp_());
        CASES.one("fill_", a -> a.clone().fill_(2.0).mul(a));
        CASES.one("zero_", a -> a.clone().zero_().add(a));
        CASES.two("buffer", (a, b) -> Torch.zeros(new int[] {2, 3}, a.dtype()).add_(a).mul_(b).add_(a.mul(2.0)));
        CASES.one("copy_", a -> Torch.zeros(new int[] {2, 3}, a.dtype()).copy_(a).mul(3.0));
        CASES.one("copy_float64_into_float32", a -> Torch.zeros(3).copy_(a));
        CASES.one("copy_float_into_int64", a -> Torch.zeros(new int[] {3}, DType.INT64).copy_(a.detach()));
        CASES.one("int64_steps", a -> a.clone().add_(3).mul_(2).clamp_(-4, 8));
        onCloneWith("float32_add_float64", Tensor::add_);
    }

    @TestFactory
    List<DynamicTest> everyCaseGivesWhatPyTorchGives() {
        return Fixtures.tests("tensor/inplace.json", CASES);
    }
}
