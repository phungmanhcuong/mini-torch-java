package minitorch;

import java.util.List;
import java.util.function.Supplier;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/** Making tensors against real PyTorch: fixtures/tensor/creation.json, written by tools/record_tensor_fixtures.py. */
class CreationFixturesTest {
    private static final Fixtures.Cases CASES = new Fixtures.Cases();

    private static void none(String name, Supplier<Tensor> make) {
        CASES.list(name, in -> make.get());
    }

    static {
        none("zeros_int64", () -> Torch.zeros(new int[] {2, 3}, DType.INT64));
        none("ones_bool", () -> Torch.ones(new int[] {2}, DType.BOOL));
        none("full_float64", () -> Torch.full(new int[] {2, 2}, 2.5, DType.FLOAT64));
        none("full_int64_cut", () -> Torch.full(new int[] {3}, 7, DType.INT64));
        none("arange_float", () -> Torch.arange(0.0, 1.0, 0.1));
        none("arange_negative_step", () -> Torch.arange(5.0, -1.0, -1.5));
        none("arange_int64", () -> Torch.arange(2, 11, 3, DType.INT64));
        none("arange_float64", () -> Torch.arange(-1.0, 1.0, 0.25, DType.FLOAT64));
        none("linspace", () -> Torch.linspace(-1.0, 2.0, 7));
        none("linspace_float64", () -> Torch.linspace(0.0, 1.0, 11, DType.FLOAT64));
        none("linspace_one", () -> Torch.linspace(3.0, 5.0, 1));
        none("linspace_none", () -> Torch.linspace(3.0, 5.0, 0));
        none("logspace", () -> Torch.logspace(-2.0, 2.0, 5, 10.0));
        none("logspace_base2", () -> Torch.logspace(0.0, 3.0, 4, 2.0));
        none("eye", () -> Torch.eye(3));
        none("eye_wide", () -> Torch.eye(2, 4));
        none("eye_int64", () -> Torch.eye(3, 2, DType.INT64));
        CASES.one("zeros_like", Torch::zerosLike);
        CASES.one("ones_like_int64", Torch::onesLike);
        CASES.one("full_like", a -> Torch.fullLike(a, -3.5));
        CASES.one("full_like_bool", a -> Torch.fullLike(a, 2.0));
        CASES.one("clone", a -> a.clone().mul(2.0));
        CASES.one("int64_clone", Tensor::clone);
    }

    @TestFactory
    List<DynamicTest> everyCaseGivesWhatPyTorchGives() {
        return Fixtures.tests("tensor/creation.json", CASES);
    }
}
