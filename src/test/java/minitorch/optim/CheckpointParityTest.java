package minitorch.optim;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.net.URISyntaxException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.io.Checkpoint;

import org.junit.jupiter.api.Test;

/**
 * A run that PyTorch stopped after 5 steps and saved with tools/checkpoint.py goes on here from the file and must
 * give PyTorch's weights and rates at each of the next 7 steps (tools/record_checkpoint_parity.py).
 */
class CheckpointParityTest {
    private static Path resource(String name) {
        try {
            return Path.of(CheckpointParityTest.class.getResource("/parity/optim/" + name).toURI());
        } catch (URISyntaxException e) {
            throw new IllegalStateException(e);
        }
    }

    private interface Setup {
        LRScheduler make(Parity.Problem p, Optimizer[] made);
    }

    private static void resume(String name, Setup setup) {
        Parity.Problem p = new Parity.Problem();
        Optimizer[] made = new Optimizer[1];
        LRScheduler schedule = setup.make(p, made);
        Optimizer optimizer = made[0];
        Map<String, Object> saved = Checkpoint.load(resource("checkpoint_" + name + ".safetensors"));
        Map<String, Tensor> model = Checkpoint.tensors(saved.get("model"));
        System.arraycopy(model.get("w").data(), 0, p.w.data(), 0, p.w.numel());
        System.arraycopy(model.get("b").data(), 0, p.b.data(), 0, p.b.numel());
        optimizer.loadStateDict(Checkpoint.map(saved.get("optimizer")));
        schedule.loadStateDict(Checkpoint.map(saved.get("scheduler")));
        assertEquals(5L, saved.get("epoch"));
        int step = 5;
        for (Object item : Expected.list(Parity.cases("checkpoint.json").get(name).get("after"))) {
            step++;
            optimizer.zeroGrad();
            Tensor loss = p.loss();
            loss.backward();
            optimizer.step();
            if (schedule instanceof ReduceLROnPlateau plateau) {
                plateau.step(loss.item());
            } else {
                schedule.step();
            }
            Map<String, Object> expected = Expected.map(item);
            String what = name + " step " + step;
            Expected.assertSame(new Tensor(Expected.floats(expected.get("w")), 3, 1), p.w, what + ": w");
            Expected.assertSame(new Tensor(Expected.floats(expected.get("b")), 1), p.b, what + ": b");
            List<Object> rates = Expected.list(expected.get("lr"));
            for (int g = 0; g < rates.size(); g++) {
                assertEquals(Parity.number(rates.get(g)), optimizer.paramGroups().get(g).lr(), 1e-12, what + ": lr");
            }
        }
    }

    @Test
    void adamWithAmsgradAndStepLRGoesOnFromPyTorchsCheckpoint() {
        resume("adam_steplr", (p, made) -> {
            made[0] = new Adam(List.of(p.w), 0.05, 0.9, 0.999, 1e-8, 0.01, true);
            made[0].addParamGroup(List.of(p.b), Map.of("lr", 0.1));
            return new StepLR(made[0], 2, 0.5);
        });
    }

    @Test
    void nadamWithOneCycleGoesOnFromPyTorchsCheckpoint() {
        resume("nadam_onecycle", (p, made) -> {
            made[0] = new NAdam(p.both(), 0.1);
            return new OneCycleLR(made[0], 0.2, 12);
        });
    }

    @Test
    void nesterovSgdWithReduceLROnPlateauGoesOnFromPyTorchsCheckpoint() {
        resume("sgd_plateau", (p, made) -> {
            made[0] = new SGD(p.both(), 0.1, 0.9, 0.0, 0.0, true);
            return new ReduceLROnPlateau(made[0], "min", 0.5, 0);
        });
    }
}
