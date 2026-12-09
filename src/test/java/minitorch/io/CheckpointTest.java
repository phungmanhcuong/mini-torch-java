package minitorch.io;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Tensor;
import minitorch.Torch;
import minitorch.nn.Linear;
import minitorch.nn.MSELoss;
import minitorch.optim.Adam;
import minitorch.optim.CosineAnnealingLR;
import minitorch.optim.LRScheduler;
import minitorch.optim.Optimizer;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** A whole training state in one file, read back as it was written. */
class CheckpointTest {
    @TempDir
    Path folder;

    @Test
    void everyKindOfValueComesBack() {
        Map<String, Object> tree = new LinkedHashMap<>();
        tree.put("weights", Map.of("a", Torch.arange(6).reshape(2, 3)));
        List<Object> list = new ArrayList<>(Arrays.asList(1, 2L, 0.1, 1e-8, Float.valueOf(0.5f), true, "text", null,
                                                          Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                                                          Double.NaN, Torch.scalar(3)));
        tree.put("list", list);
        Path file = folder.resolve("all.safetensors");
        Checkpoint.save(tree, file);
        Map<String, Object> back = Checkpoint.load(file);
        Tensor a = Checkpoint.tensors(back.get("weights")).get("a");
        assertEquals(Torch.arange(6).reshape(2, 3).shape(), a.shape());
        assertArrayEquals(Torch.arange(6).data(), a.data());
        List<?> values = (List<?>) back.get("list");
        assertEquals(List.of(1L, 2L, 0.1, 1e-8, 0.5, true, "text"), values.subList(0, 7));
        assertNull(values.get(7));
        assertEquals(Double.POSITIVE_INFINITY, values.get(8));
        assertEquals(Double.NEGATIVE_INFINITY, values.get(9));
        assertTrue(Double.isNaN((Double) values.get(10)));
        assertEquals(3f, ((Tensor) values.get(11)).item());
        Map<String, Tensor> plain = Safetensors.load(file);
        assertEquals(List.of("weights/a", "list/11"), new ArrayList<>(plain.keySet()), "tensors under their paths");
        assertEquals(Checkpoint.FORMAT, Safetensors.read(file).metadata().get("format"));
    }

    @Test
    void aRunStoppedAndResumedGoesOnAsIfItNeverStopped() {
        Tensor x = Torch.arange(12).reshape(4, 3).mul(0.1);
        Tensor y = Torch.arange(4).reshape(4, 1).mul(0.5);
        Torch.manualSeed(1);
        Linear straight = new Linear(3, 1);
        Optimizer straightOptimizer = new Adam(straight.parameters(), 0.05);
        LRScheduler straightSchedule = new CosineAnnealingLR(straightOptimizer, 10);
        Torch.manualSeed(1);
        Linear stopped = new Linear(3, 1);
        Optimizer stoppedOptimizer = new Adam(stopped.parameters(), 0.05);
        LRScheduler stoppedSchedule = new CosineAnnealingLR(stoppedOptimizer, 10);
        for (int step = 0; step < 4; step++) {
            train(straight, straightOptimizer, straightSchedule, x, y);
            train(stopped, stoppedOptimizer, stoppedSchedule, x, y);
        }
        Map<String, Object> checkpoint = new LinkedHashMap<>();
        checkpoint.put("model", stopped.stateDict());
        checkpoint.put("optimizer", stoppedOptimizer.stateDict());
        checkpoint.put("scheduler", stoppedSchedule.stateDict());
        checkpoint.put("epoch", 4);
        Path file = folder.resolve("run.safetensors");
        Checkpoint.save(checkpoint, file);

        Torch.manualSeed(99);  // other starting weights: everything must come from the file
        Linear resumed = new Linear(3, 1);
        Optimizer resumedOptimizer = new Adam(resumed.parameters(), 0.05);
        LRScheduler resumedSchedule = new CosineAnnealingLR(resumedOptimizer, 10);
        Map<String, Object> saved = Checkpoint.load(file);
        resumed.loadStateDict(Checkpoint.tensors(saved.get("model")));
        resumedOptimizer.loadStateDict(Checkpoint.map(saved.get("optimizer")));
        resumedSchedule.loadStateDict(Checkpoint.map(saved.get("scheduler")));
        assertEquals(4L, saved.get("epoch"));
        for (int step = 0; step < 5; step++) {
            train(straight, straightOptimizer, straightSchedule, x, y);
            train(resumed, resumedOptimizer, resumedSchedule, x, y);
            assertArrayEquals(straight.weight().data(), resumed.weight().data(), "step " + step);
            assertArrayEquals(straight.bias().data(), resumed.bias().data(), "step " + step);
            assertArrayEquals(straightSchedule.getLastLr(), resumedSchedule.getLastLr());
        }
    }

    private static void train(Linear model, Optimizer optimizer, LRScheduler schedule, Tensor x, Tensor y) {
        optimizer.zeroGrad();
        new MSELoss().forward(model.forward(x), y).backward();
        optimizer.step();
        schedule.step();
    }

    @Test
    void whatCannotBeSavedOrIsNotACheckpointIsRefused() throws IOException {
        Path file = folder.resolve("bad.safetensors");
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.save(Map.of("$tensor", 1), file));
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.save(Map.of("a", new Object()), file));
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.save(Map.of("m", Map.of(1, 2)), file));
        Map<String, Object> clash = new LinkedHashMap<>();
        clash.put("a/b", Torch.zeros(1));
        clash.put("a", Map.of("b", Torch.zeros(1)));
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.save(clash, file));

        Safetensors.save(Map.of("w", Torch.zeros(2)), file);
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.load(file), "plain weights, no tree");
        Safetensors.save(Map.of(), Map.of("format", Checkpoint.FORMAT, "version", "2", "tree", "{}"), file);
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.load(file), "a newer version");
        Safetensors.save(Map.of(), Map.of("format", Checkpoint.FORMAT, "version", "1", "tree", "[]"), file);
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.load(file), "not a map at the top");
        Safetensors.save(Map.of(), Map.of("format", Checkpoint.FORMAT, "version", "1",
                                          "tree", "{\"a\":{\"$tensor\":\"gone\"}}"), file);
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.load(file), "a tensor the file lacks");
        Safetensors.save(Map.of("extra", Torch.zeros(1)), Map.of("format", Checkpoint.FORMAT, "version", "1",
                                                                 "tree", "{}"), file);
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.load(file), "a tensor the tree lacks");
        Safetensors.save(Map.of(), Map.of("format", Checkpoint.FORMAT, "version", "1",
                                          "tree", "{\"a\":{\"$float\":\"big\"}}"), file);
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.load(file), "an unknown number");
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.map(List.of()));
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.map(null));
        assertThrows(IllegalArgumentException.class, () -> Checkpoint.tensors(Map.of("a", 1)));
        assertTrue(Files.size(file) > 8);
    }
}
