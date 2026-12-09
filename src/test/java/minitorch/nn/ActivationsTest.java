package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;

import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/** The activations added for parity, against PyTorch (activations.json) and against finite differences. */
class ActivationsTest {
    private static final Cases CASES = new Cases("activations.json")
        .function("gelu", in -> Functional.gelu(in.get(0)))
        .function("gelu_tanh", in -> Functional.gelu(in.get(0), "tanh"))
        .function("gelu_far", in -> Functional.gelu(in.get(0), "none"))
        .function("leaky_relu", in -> Functional.leakyRelu(in.get(0)))
        .function("leaky_relu_slope", in -> Functional.leakyRelu(in.get(0), 0.2))
        .function("elu", in -> Functional.elu(in.get(0)))
        .function("elu_alpha", in -> Functional.elu(in.get(0), 0.5))
        .function("softplus", in -> Functional.softplus(in.get(0)))
        .function("softplus_beta_threshold", in -> Functional.softplus(in.get(0), 2.0, 3.0))
        .function("softplus_far", in -> Functional.softplus(in.get(0)))
        .function("mish", in -> Functional.mish(in.get(0)))
        .function("mish_far", in -> Functional.mish(in.get(0)))
        .function("hardswish", in -> Functional.hardswish(in.get(0)))
        .function("corners_leaky_relu", in -> Functional.leakyRelu(in.get(0)))
        .function("corners_elu_alpha", in -> Functional.elu(in.get(0), 0.5))
        .function("corners_hardswish", in -> Functional.hardswish(in.get(0)))
        .function("corners_softplus_threshold", in -> Functional.softplus(in.get(0), 1.0, 3.0))
        .layer("layer_gelu", GELU::new)
        .layer("layer_gelu_tanh", () -> new GELU("tanh"))
        .layer("layer_leaky_relu", () -> new LeakyReLU(0.1))
        .layer("layer_elu", () -> new ELU(1.5))
        .layer("layer_softplus", () -> new Softplus(0.5, 4.0))
        .layer("layer_mish", Mish::new)
        .layer("layer_hardswish", Hardswish::new)
        .layer("layer_softmax", () -> new Softmax(1))
        .layer("layer_log_softmax", () -> new LogSoftmax(-1))
        .withoutDifferences("corners_leaky_relu", "corners_elu_alpha", "corners_hardswish",
                            "corners_softplus_threshold");

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        CASES.assertComplete();
    }

    @TestFactory
    List<DynamicTest> everyActivationGivesWhatPyTorchGives() {
        return CASES.tests();
    }

    @Test
    void theDefaultsArePyTorchs() {
        Tensor x = Torch.tensor(-2f, -0.5f, 0.5f, 25f);
        assertArrayEquals(Functional.leakyRelu(x, 0.01).data(),
                                                           new LeakyReLU().forward(x).data());
        assertArrayEquals(Functional.elu(x, 1.0).data(), new ELU().forward(x).data());
        assertArrayEquals(Functional.softplus(x, 1.0, 20.0).data(),
                                                           new Softplus().forward(x).data());
        assertThrows(IllegalArgumentException.class, () -> new GELU("fast"));
        assertThrows(IllegalArgumentException.class, () -> Functional.gelu(x, "fast"));
    }
}
