package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.Test;

/** How modules hold their parts, and what the layers do apart from their math (which NnTest checks). */
class ModuleTest {
    /** Two layers that share one weight table, and a buffer. */
    private static final class Tied extends Module {
        final Linear first = registerModule("first", new Linear(3, 3, false));
        final Linear second = registerModule("second", new Linear(3, 3, false));
        final Parameter scale = registerParameter("scale", new Parameter(Torch.ones(1)));
        final Tensor count = registerBuffer("count", Tensor.scalar(0f));

        Tied() {
            registerModule("again", first);  // the same layer under a second name
        }

        @Override
        public Tensor forward(Tensor x) {
            return second.forward(first.forward(x)).mul(scale);
        }
    }

    @Test
    void namesFollowThePartsAndASharedWeightIsListedOnce() {
        Tied model = new Tied();
        List<String> names = new ArrayList<>();
        model.namedParameters().forEach(entry -> names.add(entry.getKey()));
        assertEquals(List.of("scale", "first.weight", "second.weight"), names, "own weights first, then the parts'");
        assertEquals(3, model.parameters().size());
        assertEquals(List.of("scale", "count", "first.weight", "second.weight", "again.weight"),
                     new ArrayList<>(model.stateDict().keySet()), "the state has every name, shared ones too");
        assertSame(model.stateDict().get("first.weight"), model.stateDict().get("again.weight"));
        assertEquals(3, model.modules().size(), "a part under two names is one part, as in PyTorch");
        assertEquals(2, model.namedChildren().size(), "PyTorch lists a part under two names once");
    }

    @Test
    void namesWithADotOrEmptyAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> new Module() {
            { registerParameter("a.b", new Parameter(Torch.zeros(1))); }

            @Override
            public Tensor forward(Tensor x) {
                return x;
            }
        });
        assertThrows(IllegalArgumentException.class, () -> new Module() {
            { registerBuffer("", Torch.zeros(1)); }

            @Override
            public Tensor forward(Tensor x) {
                return x;
            }
        });
        assertThrows(IllegalArgumentException.class, () -> new Module() {
            { registerBuffer("trained", new Parameter(Torch.zeros(1))); }

            @Override
            public Tensor forward(Tensor x) {
                return x;
            }
        });
    }

    @Test
    void nothingAndATakenNameAreRefused() {
        class Holder extends Module {
            void module(String name, Module module) {
                registerModule(name, module);
            }

            void parameter(String name, Parameter parameter) {
                registerParameter(name, parameter);
            }

            void buffer(String name, Tensor buffer) {
                registerBuffer(name, buffer);
            }

            @Override
            public Tensor forward(Tensor x) {
                return x;
            }
        }
        Holder holder = new Holder();
        assertThrows(IllegalArgumentException.class, () -> holder.module("part", null));
        assertThrows(IllegalArgumentException.class, () -> holder.parameter("weight", null));
        assertThrows(IllegalArgumentException.class, () -> holder.buffer("count", null));
        holder.parameter("x", new Parameter(Torch.zeros(1)));
        assertThrows(IllegalArgumentException.class, () -> holder.buffer("x", Torch.zeros(1)));
        assertThrows(IllegalArgumentException.class, () -> holder.module("x", new ReLU()));
        assertThrows(IllegalArgumentException.class, () -> holder.module("me", holder), "a module inside itself");
        Sequential outer = new Sequential(holder);
        assertThrows(IllegalArgumentException.class, () -> holder.module("loop", outer));
        assertThrows(UnsupportedOperationException.class, () -> outer.namedChildren().get(0).setValue(null));
        holder.parameter("x", new Parameter(Torch.ones(1)));  // the same kind again: replaced
        assertEquals(1f, holder.stateDict().get("x").item());
    }

    /** PyTorch 2.10: F.linear with a weight (1, 3) and a bias (4) is refused; clipping with a NaN makes all NaN. */
    @Test
    void aBiasOfTheWrongSizeIsRefusedAndANanLengthSpreads() {
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.linear(Torch.zeros(2, 3), Torch.zeros(1, 3), Torch.zeros(4)));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.linear(Torch.zeros(2, 3), Torch.zeros(3), null));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.conv2d(Torch.zeros(1, 1, 3, 3), Torch.zeros(2, 1, 3, 3), Torch.zeros(3), 1, 0));
        Parameter one = new Parameter(Torch.zeros(1));
        Parameter two = new Parameter(Torch.zeros(2));
        one.mul(Torch.tensor(Float.NaN)).sum().backward();
        two.mul(Torch.tensor(3f, 4f)).sum().backward();
        assertTrue(Float.isNaN(Utils.clipGradNorm(List.of(one, two), 1.0)));
        assertTrue(Float.isNaN(two.grad().data()[0]) && Float.isNaN(two.grad().data()[1]));
        assertEquals(Shape.of(1, 1, 2, 2), Functional.maxPool2d(Torch.zeros(1, 1, 4, 4), 2).shape());
        assertEquals(Shape.of(1, 2, 2, 2), Functional.conv2d(Torch.zeros(1, 1, 4, 4), Torch.zeros(2, 1, 3, 3)).shape());
        assertEquals(Shape.of(1, 2, 2, 2),
                     Functional.conv2d(Torch.zeros(1, 1, 4, 4), Torch.zeros(2, 1, 3, 3), Torch.zeros(2)).shape());
        assertEquals(Shape.of(2, 1), Functional.linear(Torch.zeros(2, 3), Torch.zeros(1, 3)).shape());
        assertNull(new Conv2d(1, 2, 3, false).bias());
        assertEquals(Shape.of(3), new BatchNorm2d(3).weight().shape());
        assertEquals(Shape.of(3), new BatchNorm2d(3).bias().shape());
        assertEquals(Shape.of(3), new LayerNorm(3).weight().shape());
        assertEquals(Shape.of(3), new LayerNorm(3).bias().shape());
        assertEquals(Shape.of(2, 3), Functional.embedding(Torch.tensor(1f, 0f), Torch.zeros(4, 3)).shape());
    }

    @Test
    void loadingAStateIsStrictUnlessToldOtherwise() {
        Linear layer = new Linear(2, 2);
        Map<String, Tensor> state = new LinkedHashMap<>();
        state.put("weight", Torch.tensor(new float[] {1, 2, 3, 4}, 2, 2));
        assertThrows(IllegalArgumentException.class, () -> layer.loadStateDict(state), "bias is missing");
        Module.LoadResult loose = layer.loadStateDict(state, false);
        assertEquals(List.of("bias"), loose.missing());
        assertArrayEquals(new float[] {1, 2, 3, 4}, layer.weight().data());
        state.put("bias", Torch.tensor(5f, 6f));
        state.put("extra", Torch.zeros(1));
        assertThrows(IllegalArgumentException.class, () -> layer.loadStateDict(state));
        assertEquals(List.of("extra"), layer.loadStateDict(state, false).unexpected());
        state.remove("extra");
        Module.LoadResult all = layer.loadStateDict(state);
        assertTrue(all.missing().isEmpty() && all.unexpected().isEmpty());
        assertArrayEquals(new float[] {5f, 6f}, layer.bias().data());
        state.get("weight").data()[0] = 99f;
        assertEquals(1f, layer.weight().data()[0], "the numbers are copied, not shared");
    }

    @Test
    void aShapeThatDoesNotFitIsRefusedAndNothingIsCopied() {
        Linear layer = new Linear(2, 2);
        float[] before = layer.weight().data().clone();
        Map<String, Tensor> state = new LinkedHashMap<>();
        state.put("weight", Torch.ones(2, 2));
        state.put("bias", Torch.ones(3));
        assertThrows(IllegalArgumentException.class, () -> layer.loadStateDict(state));
        assertThrows(IllegalArgumentException.class, () -> layer.loadStateDict(state, false));
        assertArrayEquals(before, layer.weight().data());
    }

    @Test
    void trainAndEvalReachEveryPart() {
        Sequential model = new Sequential(new Linear(2, 2), new Sequential(new Dropout(0.5f)));
        assertTrue(model.isTraining());
        assertSame(model, model.eval());
        model.modules().forEach(part -> assertFalse(part.isTraining()));
        model.train();
        model.modules().forEach(part -> assertTrue(part.isTraining()));
        assertEquals(2, model.size());
        assertTrue(model.get(0) instanceof Linear);
    }

    @Test
    void zeroGradForgetsEveryGradient() {
        Linear layer = new Linear(2, 1);
        layer.forward(Torch.ones(1, 2)).sum().backward();
        assertNotNull(layer.weight().grad());
        layer.zeroGrad();
        assertNull(layer.weight().grad());
        assertNull(layer.bias().grad());
    }

    @Test
    void aSharedWeightCollectsTheGradientsOfBothUses() {
        Tied model = new Tied();
        model.loadStateDict(Map.of("first.weight", Torch.ones(3, 3), "again.weight", Torch.ones(3, 3),
                                   "second.weight", Torch.ones(3, 3), "scale", Torch.ones(1), "count", Tensor.scalar(0f)));
        Linear twice = model.first;
        twice.forward(twice.forward(Torch.ones(1, 3))).sum().backward();
        // y = W.(W.x): each weight of W gets 3 (as the outer layer: its input is 3) plus 3 (as the inner layer)
        for (float g : twice.weight().grad().data()) {
            assertEquals(6f, g);
        }
    }

    @Test
    void startingWeightsStayInsidePyTorchsDefaultRange() {
        Torch.manualSeed(0);
        Linear linear = new Linear(100, 50);
        float bound = 0.1f;  // 1 / sqrt(100)
        float low = 0f;
        float high = 0f;
        for (float w : linear.weight().data()) {
            low = Math.min(low, w);
            high = Math.max(high, w);
        }
        assertTrue(low >= -bound && low < -0.9f * bound && high <= bound && high > 0.9f * bound, low + " .. " + high);
        Conv2d conv = new Conv2d(4, 8, 5);  // bound 1 / sqrt(4 * 5 * 5) = 0.1
        for (float w : conv.weight().data()) {
            assertTrue(Math.abs(w) <= bound);
        }
        assertEquals(Shape.of(8, 4, 5, 5), conv.weight().shape());
        assertNull(new Linear(2, 2, false).bias());
        assertNull(new Conv2d(1, 1, 3, 3, 1, 0, false).bias());
        assertNull(new Conv2d(1, 1, 3, 1, 0, false).bias());
        assertArrayEquals(new float[4], new Linear(0, 4).bias().data(), "no inputs: PyTorch starts the bias at 0");
        // PyTorch 2.10 refuses Conv2d(3, 0, 3) and BatchNorm2d(0) when they are used; here they are refused when made
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(0, 4, 3));
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(3, 0, 3));
        assertThrows(IllegalArgumentException.class, () -> new BatchNorm2d(0));
        assertThrows(IllegalArgumentException.class, () -> Init.uniform(Torch.zeros(4), 2.0, 1.0));
        assertThrows(IllegalArgumentException.class, () -> Init.normal(Torch.zeros(4), 0.0, -1.0));
        Embedding table = new Embedding(1000, 16);
        double sum = 0;
        double squares = 0;
        for (float w : table.weight().data()) {
            sum += w;
            squares += w * w;
        }
        assertEquals(0.0, sum / 16000, 0.05, "the mean of a bell curve around 0");
        assertEquals(1.0, squares / 16000, 0.05, "its spread");
    }

    @Test
    void dropoutZeroesAShareInTrainingAndNothingInTestMode() {
        Torch.manualSeed(0);
        Dropout dropout = new Dropout(0.25f);
        Tensor x = Torch.ones(10_000).requiresGrad(true);
        Tensor out = dropout.forward(x);
        int zeros = 0;
        for (float value : out.data()) {
            assertTrue(value == 0f || Math.abs(value - 1f / 0.75f) < 1e-6f, "a number is dropped or scaled up");
            zeros += value == 0f ? 1 : 0;
        }
        assertEquals(2500, zeros, 150, "about a quarter");
        out.sum().backward();
        assertArrayEquals(out.data(), x.grad().data(), "the gradient goes through the same mask");
        dropout.eval();
        assertSame(x, dropout.forward(x));
        assertSame(x, new Dropout(0f).forward(x));
        assertArrayEquals(new float[3], new Dropout(1f).forward(Torch.ones(3)).data());
        Tensor endless = Torch.tensor(Float.POSITIVE_INFINITY, -2f).requiresGrad(true);
        Tensor dropped = new Dropout(1.0).forward(endless);  // PyTorch 2.10: [nan, -0.0], gradient [0, 0]
        assertTrue(Float.isNaN(dropped.data()[0]), "infinity times 0, as in PyTorch");
        assertEquals(-0f, dropped.data()[1]);
        dropped.sum().backward();
        assertArrayEquals(new float[2], endless.grad().data());
        assertThrows(IllegalArgumentException.class, () -> new Dropout(1.5f));
        assertThrows(IllegalArgumentException.class, () -> new Dropout(Double.NaN));
        for (boolean training : new boolean[] {true, false}) {  // PyTorch refuses these in both modes
            assertThrows(IllegalArgumentException.class, () -> Functional.dropout(x, -1.0, training));
            assertThrows(IllegalArgumentException.class, () -> Functional.dropout(x, 1.5, training));
        }
    }

    @Test
    void anEmbeddingTakesIdsAsATensorToo() {
        Embedding table = new Embedding(5, 2);
        Tensor byTensor = table.forward(Torch.tensor(new float[] {4, 0, 0, 3}, 2, 2));
        Tensor byNumbers = table.forward(new int[] {4, 0, 0, 3}, 2, 2);
        assertEquals(Shape.of(2, 2, 2), byTensor.shape());
        assertArrayEquals(byNumbers.data(), byTensor.data());
        assertThrows(IllegalArgumentException.class, () -> table.forward(Torch.tensor(1.5f)));
        assertThrows(IndexOutOfBoundsException.class, () -> table.forward(new int[] {5}, 1));
        assertThrows(IndexOutOfBoundsException.class, () -> table.forward(new int[] {-1}, 1));
        assertThrows(IllegalArgumentException.class, () -> table.forward(new int[] {1, 2}, 3));
    }

    @Test
    void theLossRefusesWhatItCannotScore() {
        Tensor scores = Torch.zeros(2, 3);
        assertThrows(IndexOutOfBoundsException.class, () -> Functional.crossEntropy(scores, new int[] {0, 3}));
        assertThrows(IndexOutOfBoundsException.class, () -> Functional.crossEntropy(scores, new int[] {0, -1}));
        assertThrows(IllegalArgumentException.class, () -> Functional.crossEntropy(scores, new int[] {0}));
        assertThrows(IllegalArgumentException.class, () -> Functional.crossEntropy(Torch.zeros(2, 3, 4), new int[] {0, 1}));
        assertTrue(Float.isNaN(Functional.crossEntropy(scores, new int[] {-100, -100}).item()), "no row counted");
        assertEquals((float) Math.log(3), Functional.crossEntropy(scores, new int[] {7, 1}, 7).item(), 1e-6f,
                     "another number can mark the rows to leave out");
        assertThrows(IllegalArgumentException.class, () -> Functional.mseLoss(Torch.zeros(2), Torch.zeros(3)));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.embedding(new int[] {0, 1}, new int[] {2}, Torch.zeros(5, 4, 1)));
    }

    /** PyTorch 2.10: cross-entropy of the scores [1e18, 1e18] with class 0 is ln 2, with the gradient [-0.5, 0.5]. */
    @Test
    void hugeScoresKeepTheirSmallDifferences() {
        Tensor scores = Torch.tensor(new float[] {1e18f, 1e18f}, 1, 2).requiresGrad(true);
        Tensor loss = Functional.crossEntropy(scores, new int[] {0});
        assertEquals((float) Math.log(2), loss.item(), 1e-6f);
        loss.backward();
        assertArrayEquals(new float[] {-0.5f, 0.5f}, scores.grad().data(), 1e-6f);
    }

    @Test
    void theLayersRefuseShapesTheyCannotTake() {
        assertThrows(IllegalArgumentException.class, () -> new Linear(3, 2).forward(Torch.zeros(2, 4)));
        assertThrows(IllegalArgumentException.class, () -> new LayerNorm(3).forward(Torch.zeros(2, 4)));
        assertThrows(IllegalArgumentException.class, () -> new RMSNorm(3, 1e-5).forward(Torch.zeros(2, 4)));
        assertEquals(Shape.of(3), new RMSNorm(3, 1e-5).weight().shape());
        assertArrayEquals(Torch.tensor(-1f, 2f).silu().data(), new SiLU().forward(Torch.tensor(-1f, 2f)).data());
        assertArrayEquals(Torch.tensor(-1f, 2f).silu().data(), Functional.silu(Torch.tensor(-1f, 2f)).data());
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(1, 2, 3).forward(Torch.zeros(1, 8, 8)));
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(1, 2, 3).forward(Torch.zeros(1, 2, 8, 8)));
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(1, 2, 3).forward(Torch.zeros(1, 1, 2, 2)));
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(1, 2, 0));
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(1, 2, 3, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> new Conv2d(1, 2, 3, 1, -1));
        assertThrows(IllegalArgumentException.class, () -> new MaxPool2d(2, 2, 2).forward(Torch.zeros(1, 1, 4, 4)));
        assertThrows(IllegalArgumentException.class, () -> new MaxPool2d(2).forward(Torch.zeros(4, 4)));
        assertThrows(IllegalArgumentException.class, () -> new MaxPool2d(2, 1, 1).forward(Torch.zeros(1, 1, 0, 2)),
                     "an image with no pixels");
        assertThrows(IllegalArgumentException.class, () -> Functional.maxPool2d(Torch.zeros(1, 0, 4, 4), 2));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.conv2d(Torch.zeros(1, 1, 0, 3), Torch.ones(1, 1, 2, 2), null, 1, 1),
                     "PyTorch 2.10 refuses an image of height 0 too");
        assertThrows(IllegalArgumentException.class, () -> new BatchNorm2d(3).forward(Torch.zeros(2, 4, 2, 2)));
        assertThrows(IllegalArgumentException.class, () -> new BatchNorm2d(3).forward(Torch.zeros(1, 3, 1, 1)),
                     "one number per channel has no spread to train on");
        assertEquals(Shape.of(1, 3, 1, 1), new BatchNorm2d(3).eval().forward(Torch.zeros(1, 3, 1, 1)).shape());
    }

    /** PyTorch 2.10: MaxPool2d(2) of [[1, nan], [0, 2]] is nan. */
    @Test
    void maxPoolLetsANanThrough() {
        Tensor image = Torch.tensor(new float[] {1f, Float.NaN, 0f, 2f}, 1, 1, 2, 2);
        assertTrue(Float.isNaN(new MaxPool2d(2).forward(image).item()));
        Tensor first = Torch.tensor(new float[] {Float.NaN, 1f, 0f, 2f}, 1, 1, 2, 2);
        assertTrue(Float.isNaN(new MaxPool2d(2).forward(first).item()));
    }

    @Test
    void batchNormInTestModeGivesOneImageTheSameAnswerInAnyBatch() {
        Torch.manualSeed(2);
        BatchNorm2d norm = new BatchNorm2d(2);
        norm.forward(Torch.randn(8, 2, 3, 3));  // training mode: fills the running numbers
        assertEquals(1f, norm.stateDict().get("num_batches_tracked").item());
        norm.eval();
        Tensor image = Torch.randn(1, 2, 3, 3);
        Tensor alone = norm.forward(image);
        Tensor together = norm.forward(Torch.cat(List.of(image, Torch.randn(3, 2, 3, 3)), 0)).slice(0, 0, 1);
        assertArrayEquals(alone.data(), together.data());
        float[] mean = norm.runningMean().data().clone();
        norm.forward(Torch.randn(4, 2, 3, 3));
        assertArrayEquals(mean, norm.runningMean().data(), "test mode does not move the running numbers");
        assertEquals(1f, norm.stateDict().get("num_batches_tracked").item());
    }
}
