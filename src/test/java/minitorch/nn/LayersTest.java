package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;

import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/** The layers and functions added for parity, against PyTorch (layers.json) and against finite differences. */
class LayersTest {
    private static final Cases CASES = new Cases("layers.json")
        .layer("bilinear", () -> new Bilinear(3, 4, 5), m -> in -> m.forward(in.get(0), in.get(1)))
        .layer("bilinear_no_bias_batch", () -> new Bilinear(3, 2, 4, false), m -> in -> m.forward(in.get(0), in.get(1)))
        .layer("embedding_padding", () -> new Embedding(6, 3, 2))
        .layer("embedding_padding_negative", () -> new Embedding(6, 3, -1))
        .layer("flatten_middle", () -> new Flatten(1, 2))
        .layer("flatten_last_two", () -> new Flatten(-2, -1))
        .layer("flatten_first", () -> new Flatten(0, 1))
        .layer("layer_norm_two_axes", () -> new LayerNorm(new int[] {4, 5}))
        .layer("group_norm", () -> new GroupNorm(2, 4))
        .layer("group_norm_image", () -> new GroupNorm(3, 6))
        .layer("group_norm_no_affine", () -> new GroupNorm(4, 4, 1e-5, false))
        .layer("batch_norm_1d_rows", () -> new BatchNorm1d(3))
        .layer("batch_norm_1d_sequences", () -> new BatchNorm1d(3, 1e-3, 0.3))
        .layer("batch_norm_1d_eval", () -> new BatchNorm1d(3).eval())
        .function("pad_constant", in -> Functional.pad(in.get(0), 1, 2))
        .function("pad_constant_value_three_axes",
                  in -> Functional.pad(in.get(0), new int[] {0, 1, 2, 0, 1, 1}, "constant", 1.5))
        .function("pad_negative", in -> Functional.pad(in.get(0), -1, 2, 1, -2))
        .function("pad_reflect", in -> Functional.pad(in.get(0), new int[] {1, 3, 2, 1}, "reflect", 0))
        .function("pad_reflect_one_axis", in -> Functional.pad(in.get(0), new int[] {2, 1}, "reflect", 0))
        .function("pad_replicate", in -> Functional.pad(in.get(0), new int[] {1, 3, 2, 1}, "replicate", 0))
        .function("pad_replicate_one_axis", in -> Functional.pad(in.get(0), new int[] {2, 1}, "replicate", 0))
        .function("pad_circular", in -> Functional.pad(in.get(0), new int[] {1, 3, 2, 1}, "circular", 0))
        .function("pad_circular_one_axis", in -> Functional.pad(in.get(0), new int[] {2, 1}, "circular", 0))
        .function("normalize", in -> Functional.normalize(in.get(0)))
        .function("normalize_p1_dim0", in -> Functional.normalize(in.get(0), 1.0, 0, 1e-12))
        .function("normalize_p3_last", in -> Functional.normalize(in.get(0), 3.0, -1, 1e-12))
        .function("normalize_zero_row", in -> Functional.normalize(in.get(0)))
        // the padding row is read like any other but gets no gradient on purpose; a zero row sits on a corner
        .withoutDifferences("embedding_padding", "embedding_padding_negative", "normalize_zero_row");

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        CASES.assertComplete();
    }

    @TestFactory
    List<DynamicTest> everyLayerGivesWhatPyTorchGives() {
        return CASES.tests();
    }

    @Test
    void oneHotRowsAreAsInPyTorch() {
        Tensor rows = Functional.oneHot(new int[] {2, 0, 1}, 4);
        assertEquals(Shape.of(3, 4), rows.shape());
        assertArrayEquals(new float[] {0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0}, rows.data());
        Tensor grid = Functional.oneHot(new int[] {1, 0, 2, 1}, new int[] {2, 2}, -1);
        assertEquals(Shape.of(2, 2, 3), grid.shape());
        assertArrayEquals(new float[] {0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0}, grid.data());
        assertThrows(IndexOutOfBoundsException.class, () -> Functional.oneHot(new int[] {4}, 4));
        assertThrows(IndexOutOfBoundsException.class, () -> Functional.oneHot(new int[] {-1}, 4));
        assertThrows(IllegalArgumentException.class, () -> Functional.oneHot(new int[] {1, 2}, new int[] {3}, 4));
    }

    @Test
    void badSettingsAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> new Embedding(4, 2, 4));
        assertThrows(IllegalArgumentException.class, () -> new Embedding(4, 2, -5));
        assertThrows(IllegalArgumentException.class, () -> new GroupNorm(3, 4));
        assertThrows(IllegalArgumentException.class, () -> new GroupNorm(2, 4).forward(Torch.zeros(2, 6, 3)));
        assertThrows(IllegalArgumentException.class, () -> new LayerNorm(new int[0]));
        assertThrows(IllegalArgumentException.class, () -> new LayerNorm(new int[] {4, 5}).forward(Torch.zeros(4, 4)));
        assertThrows(IllegalArgumentException.class, () -> new Flatten(2, 1).forward(Torch.zeros(2, 3, 4)));
        assertThrows(IllegalArgumentException.class, () -> new BatchNorm1d(3).forward(Torch.zeros(2, 3, 4, 5)));
        assertThrows(IllegalArgumentException.class, () -> new BatchNorm1d(3).forward(Torch.zeros(1, 3)));
        assertThrows(IllegalArgumentException.class, () -> new BatchNorm1d(0));
        assertThrows(IllegalArgumentException.class, () -> new Bilinear(0, 2, 3));
        assertThrows(IllegalArgumentException.class,
                     () -> new Bilinear(3, 2, 4).forward(Torch.zeros(2, 3), Torch.zeros(3, 2)));
        assertThrows(UnsupportedOperationException.class, () -> new Bilinear(3, 2, 4).forward(Torch.zeros(2, 3)));
        Tensor x = Torch.zeros(2, 3);
        assertThrows(IllegalArgumentException.class, () -> Functional.pad(x, 1));
        assertThrows(IllegalArgumentException.class, () -> Functional.pad(x, new int[] {3, 0}, "reflect", 0));
        assertThrows(IllegalArgumentException.class, () -> Functional.pad(x, new int[] {1, 0}, "wrap", 0));
        assertThrows(IllegalArgumentException.class, () -> Functional.pad(x, -2, -2));
        assertThrows(IllegalArgumentException.class, () -> Functional.normalize(x, 0.0, 1, 1e-12));
        assertThrows(IllegalArgumentException.class, () -> new Embedding(4, 2).forward(Torch.tensor(0.5f)));
    }

    @Test
    void theStartingWeightsAreAsInPyTorch() {
        Embedding table = new Embedding(5, 3, 1);
        assertArrayEquals(new float[3], java.util.Arrays.copyOfRange(table.weight().data(), 3, 6));
        GroupNorm affine = new GroupNorm(2, 4);
        assertArrayEquals(new float[] {1, 1, 1, 1}, affine.weight().data());
        assertNull(new GroupNorm(2, 4, 1e-5, false).weight());
        assertEquals(List.of("weight", "bias", "running_mean", "running_var", "num_batches_tracked"),
                     List.copyOf(new BatchNorm1d(2).stateDict().keySet()));
        assertNull(new Bilinear(3, 2, 4, false).bias());
        assertEquals(Shape.of(4, 3, 2), new Bilinear(3, 2, 4).weight().shape());
    }
}
