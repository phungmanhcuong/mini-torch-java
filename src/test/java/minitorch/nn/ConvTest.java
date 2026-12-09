package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;

import minitorch.Shape;
import minitorch.Torch;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/** Convolutions and pooling with every option, against PyTorch (conv.json) and against finite differences. */
class ConvTest {
    private static final int[] ONE = {1};

    private static final Cases CASES = new Cases("conv.json")
        .layer("conv1d", () -> new Conv1d(3, 4, 3))
        .layer("conv1d_stride_pad_dilation", () -> new Conv1d(2, 4, 3, 2, 2, 2, 1, true))
        .layer("conv1d_groups_no_bias", () -> new Conv1d(4, 6, 2, 1, 0, 1, 2, false))
        .layer("conv1d_depthwise", () -> new Conv1d(3, 3, 3, 1, 1, 1, 3, true))
        .layer("conv2d_dilation", () -> new Conv2d(2, 3, 3, 1, 1, 2, 1, true))
        .layer("conv2d_groups", () -> new Conv2d(4, 6, 3, 2, 1, 1, 2, true))
        .layer("conv2d_sides", () -> new Conv2d(2, 3, new int[] {3, 2}, new int[] {2, 1}, new int[] {1, 0},
                                                new int[] {1, 2}, 1, true))
        .layer("conv2d_depthwise", () -> new Conv2d(3, 6, 3, 1, 0, 1, 3, true))
        .layer("conv_transpose1d", () -> new ConvTranspose1d(3, 2, 3))
        .layer("conv_transpose1d_all", () -> new ConvTranspose1d(4, 6, 3, 2, 1, 1, 2, true, 2))
        .layer("conv_transpose2d", () -> new ConvTranspose2d(3, 2, 3))
        .layer("conv_transpose2d_stride_pad", () -> new ConvTranspose2d(2, 3, 4, 2, 1, 0, 1, true, 1))
        .layer("conv_transpose2d_all", () -> new ConvTranspose2d(4, 2, new int[] {3, 2}, new int[] {2, 3},
                                                                 new int[] {1, 0}, new int[] {1, 2}, 2, false,
                                                                 new int[] {1, 2}))
        .layer("max_pool1d", () -> new MaxPool1d(3, 2, 1, 1, false))
        .layer("max_pool1d_dilation_ceil", () -> new MaxPool1d(2, 2, 0, 2, true))
        .layer("max_pool2d_sides", () -> new MaxPool2d(new int[] {3, 2}, new int[] {2, 1}, new int[] {1, 0}, ONE,
                                                       false))
        .layer("max_pool2d_dilation", () -> new MaxPool2d(new int[] {2}, ONE, new int[] {0}, new int[] {2}, false))
        .layer("max_pool2d_ceil", () -> new MaxPool2d(new int[] {3}, new int[] {2}, new int[] {0}, ONE, true))
        .layer("max_pool2d_ceil_pad", () -> new MaxPool2d(new int[] {3}, new int[] {2}, ONE, ONE, true))
        .layer("avg_pool1d", () -> new AvgPool1d(3, 2, 1, false, true))
        .layer("avg_pool1d_no_pad_count_ceil", () -> new AvgPool1d(3, 2, 1, true, false))
        .layer("avg_pool2d", () -> new AvgPool2d(2))
        .layer("avg_pool2d_pad", () -> new AvgPool2d(new int[] {3}, new int[] {2}, ONE, false, true))
        .layer("avg_pool2d_pad_not_counted", () -> new AvgPool2d(new int[] {3}, new int[] {2}, ONE, false, false))
        .layer("avg_pool2d_ceil", () -> new AvgPool2d(new int[] {3, 2}, new int[] {2}, new int[] {1, 0}, true,
                                                      true))
        .layer("avg_pool2d_ceil_not_counted", () -> new AvgPool2d(new int[] {3}, new int[] {2}, ONE, true, false))
        .layer("adaptive_avg_pool1d", () -> new AdaptiveAvgPool1d(4))
        .layer("adaptive_avg_pool2d", () -> new AdaptiveAvgPool2d(3, 4))
        .layer("adaptive_avg_pool2d_one", () -> new AdaptiveAvgPool2d(1))
        .layer("adaptive_avg_pool2d_bigger", () -> new AdaptiveAvgPool2d(5, 3))
        .function("f_conv2d_all", in -> Functional.conv2d(in.get(0), in.get(1), in.get(2), new int[] {1, 2},
                                                          new int[] {2, 1}, new int[] {2, 1}, 2))
        .function("f_conv_transpose2d", in -> Functional.convTranspose2d(in.get(0), in.get(1), null, new int[] {2},
                                                                         ONE, ONE, 1, ONE));

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        CASES.assertComplete();
    }

    @TestFactory
    List<DynamicTest> everyConvolutionAndPoolingGivesWhatPyTorchGives() {
        return CASES.tests();
    }

    @Test
    void shapesAndDefaultsAreAsInPyTorch() {
        assertEquals(Shape.of(6, 2, 3), new Conv1d(4, 6, 3, 1, 0, 1, 2, true).weight().shape());
        assertEquals(Shape.of(4, 3, 2, 5), new ConvTranspose2d(4, 6, new int[] {2, 5}, ONE, new int[] {0},
                                                               new int[] {0}, 2, true, ONE).weight().shape());
        assertNull(new ConvTranspose1d(2, 2, 3, 1, 0, 0, 1, false, 1).bias());
        assertEquals(Shape.of(2, 3, 4), new MaxPool1d(2).forward(Torch.zeros(2, 3, 9)).shape());
        assertEquals(Shape.of(2, 3, 2, 2), new AvgPool2d(2).forward(Torch.zeros(2, 3, 5, 4)).shape());
        assertEquals(Shape.of(2, 3, 2, 2), Functional.avgPool2d(Torch.zeros(2, 3, 5, 4), 2).shape());
        assertEquals(Shape.of(2, 3, 1, 1), Functional.adaptiveAvgPool2d(Torch.zeros(2, 3, 5, 4), 1).shape());
        assertEquals(Shape.of(2, 3, 7), new ConvTranspose1d(3, 3, 3).forward(Torch.zeros(2, 3, 5)).shape());
        assertEquals(Shape.of(1, 2, 3), Functional.conv1d(Torch.zeros(1, 1, 5), Torch.zeros(2, 1, 3), null).shape());
        assertEquals(Shape.of(1, 2, 4, 4),
                     Functional.convTranspose2d(Torch.zeros(1, 1, 2, 2), Torch.zeros(1, 2, 3, 3), null).shape());
        assertEquals(Shape.of(0, 2, 3, 3), new Conv2d(1, 2, 3).forward(Torch.zeros(0, 1, 5, 5)).shape());
    }

    @Test
    void badSettingsAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(4, 6, 3, 1, 0, 1, 3, true));
        assertThrows(IllegalArgumentException.class, () -> new Conv1d(3, 4, 3, 1, 0, 0, 1, true));
        assertThrows(IllegalArgumentException.class, () -> new Conv1d(3, 4, 3).forward(Torch.zeros(3, 5)));
        assertThrows(IllegalArgumentException.class, () -> new Conv1d(3, 4, 3).forward(Torch.zeros(1, 3, 2)));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.conv1d(Torch.zeros(1, 3, 5), Torch.zeros(4, 3, 3, 3), null));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.conv2d(Torch.zeros(1, 3, 5, 5), Torch.zeros(4, 3, 3), null));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.convTranspose1d(Torch.zeros(1, 3, 5), Torch.zeros(3, 2, 3, 3), null, 1, 0, 0, 1, 1));
        assertThrows(IllegalArgumentException.class,
                     () -> new ConvTranspose2d(2, 2, 3, 2, 0, 2, 1, true, 1).forward(Torch.zeros(1, 2, 3, 3)));
        assertThrows(IllegalArgumentException.class,
                     () -> new ConvTranspose2d(2, 2, 1, 1, 2, 0, 1, true, 1).forward(Torch.zeros(1, 2, 3, 3)));
        assertThrows(IllegalArgumentException.class,
                     () -> new ConvTranspose2d(2, 2, 3).forward(Torch.zeros(1, 3, 3, 3)));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.convTranspose2d(Torch.zeros(1, 2, 3, 3), Torch.zeros(2, 2, 3, 3),
                                                      Torch.zeros(3)));
        assertThrows(IllegalArgumentException.class, () -> new MaxPool1d(2, 2, 2, 1, false));
        assertThrows(IllegalArgumentException.class, () -> new AvgPool2d(0));
        assertThrows(IllegalArgumentException.class, () -> new AvgPool1d(2).forward(Torch.zeros(1, 2, 1)));
        assertThrows(IllegalArgumentException.class, () -> new AdaptiveAvgPool2d(0, 2));
        assertThrows(IllegalArgumentException.class, () -> new AdaptiveAvgPool1d(0));
        assertThrows(IllegalArgumentException.class, () -> Functional.adaptiveAvgPool2d(Torch.zeros(1, 2, 3, 3), 1, 0));
        assertThrows(IllegalArgumentException.class, () -> Functional.adaptiveAvgPool1d(Torch.zeros(2, 3), 2));
        assertThrows(IllegalArgumentException.class, () -> Functional.maxPool1d(Torch.zeros(2, 3), 2, 2, 0, 1, false));
        assertThrows(IllegalArgumentException.class, () -> Functional.avgPool1d(Torch.zeros(2, 3), 2, 2, 0, false, true));
        assertThrows(IllegalArgumentException.class, () -> Functional.conv2d(Torch.zeros(1, 1, 3, 3),
            Torch.zeros(1, 1, 3, 3), null, new int[] {1, 2, 3}, ONE, ONE, 1));
    }
}
