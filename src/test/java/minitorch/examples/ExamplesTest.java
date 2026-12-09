package minitorch.examples;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.io.Json;
import minitorch.io.Safetensors;
import minitorch.optim.Adam;
import minitorch.optim.Optimizer;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The three examples; the digit reader is compared with the same program in real PyTorch (tools/digits_torch.py). */
class ExamplesTest {
    @Test
    void fitLineFindsTheLine() {
        float[] line = FitLine.fit(200);
        assertEquals(2f, line[0], 1e-3f);
        assertEquals(1f, line[1], 1e-3f);
    }

    @Test
    void anOrderThatDoesNotNameEveryExampleIsRefused() {
        Digits.Data four = new Digits.Data(minitorch.Torch.zeros(4, 1, 8, 8), new int[4]);
        Digits.Net net = new Digits.Net();
        org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class,
            () -> Digits.epoch(net, new Adam(net.parameters(), 0.01), four, new int[] {2, 3}));
        org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class,
            () -> new Digits.Data(minitorch.Torch.zeros(4, 1, 8, 8), new int[3]));
        net.eval();
        Digits.right(net, four);
        org.junit.jupiter.api.Assertions.assertFalse(net.isTraining(), "counting leaves the model's mode as it was");
    }

    @Test
    void aTrainingRunStoppedAndResumedFromItsCheckpointEndsAsOneThatNeverStopped(@TempDir Path folder) {
        List<Float> straight = TrainLoop.train(8, null, 8);
        assertEquals(8, straight.size());
        assertTrue(straight.get(7) < straight.get(0) / 4, "the validation loss falls: " + straight);
        Path file = folder.resolve("run.safetensors");
        List<Float> resumed = new ArrayList<>(TrainLoop.train(8, file, 5));
        assertEquals(straight.subList(0, 5), resumed);
        resumed.addAll(TrainLoop.train(8, file, 8));
        assertEquals(straight, resumed, "the same numbers after stopping at epoch 5 and going on from the file");
    }

    @Test
    void xorIsLearned() {
        float[] out = Xor.train(0, 500);
        float[] wanted = {0f, 1f, 1f, 0f};
        for (int i = 0; i < 4; i++) {
            assertEquals(wanted[i], out[i], 0.1f, "answer " + i);
        }
    }

    /**
     * From PyTorch's starting weights, on the same batches in the same order, for 5 passes (225 steps): every loss
     * is PyTorch's within 1% and the first 20 within 1 part in 100,000. (Each step's rounding feeds the next, so two
     * correct programs drift apart slowly: PyTorch itself moves by 4 parts in 10,000 at the last step when one
     * starting weight is changed by 0.000001.) The number of test images read right is within 1 point (3 images of
     * 360) of PyTorch's.
     */
    @Test
    void digitsTrainLikePyTorch() {
        Map<String, Object> recorded = Expected.map(Json.parse(Expected.read("digits.json")));
        Digits.Data all = Digits.load(Path.of("data", "digits.csv"));
        Digits.Data train = all.part(0, Digits.TRAIN);
        Digits.Data test = all.part(Digits.TRAIN, all.size());
        Digits.Net net = new Digits.Net();
        Map<String, Tensor> start = Safetensors.load(Path.of("expected", "digits_start.safetensors"));
        net.loadStateDict(start);
        Optimizer optimizer = new Adam(net.parameters(), ((Number) recorded.get("lr")).doubleValue());
        List<Object> expected = Expected.list(recorded.get("losses"));
        int epochs = ((Number) recorded.get("epochs")).intValue();
        double worst = 0;
        double worstEarly = 0;
        int step = 0;
        for (int epoch = 0; epoch < epochs; epoch++) {
            for (float loss : Digits.epoch(net, optimizer, train, null)) {
                double wanted = ((Number) expected.get(step++)).doubleValue();
                double off = Math.abs(loss - wanted) / wanted;
                worst = Math.max(worst, off);
                worstEarly = step <= 20 ? Math.max(worstEarly, off) : worstEarly;
                assertEquals(wanted, loss, (step <= 20 ? 1e-5 : 1e-2) * wanted, "the loss of step " + step);
            }
        }
        assertEquals(expected.size(), step, "the number of steps");
        int right = Digits.right(net, test);
        int expectedRight = ((Number) recorded.get("test_right")).intValue();
        System.out.println("digits: worst relative difference of a loss " + worst + " (first 20 steps: " + worstEarly
                           + "); test right " + right + " (PyTorch " + expectedRight + ")");
        assertTrue(Math.abs(right - expectedRight) <= 3, "test images right: " + right + ", PyTorch " + expectedRight);
        assertTrue(right > 0.95 * test.size(), "at least 95% right, got " + right + " of " + test.size());
    }
}
