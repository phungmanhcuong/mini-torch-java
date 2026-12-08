package minitorch.examples;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.io.Json;
import minitorch.nn.Parameter;
import minitorch.nn.Utils;
import minitorch.optim.AdamW;

import org.junit.jupiter.api.Test;

/**
 * The language model of example 4 against the same model in real PyTorch (tools/smollm_torch.py tiny): a tiny one
 * with random weights, so that the test file is small. The real 135-million-weight model is checked by
 * SmolLmCheck, on a machine that has its weight files.
 */
class SmolLmTest {
    private final Map<String, Object> recorded = Expected.map(Json.parse(Expected.read("smollm_tiny.json")));
    private final int rows = ((Number) recorded.get("rows")).intValue();
    private final int length = ((Number) recorded.get("length")).intValue();
    private final int[] ids = Expected.ints(recorded.get("ids"));
    private final int[] labels = Expected.ints(recorded.get("labels"));

    private SmolLm.Net net() {
        Map<String, Object> c = Expected.map(recorded.get("config"));
        SmolLm.Net net = new SmolLm.Net(new SmolLm.Config(whole(c, "vocab_size"), whole(c, "hidden_size"),
            whole(c, "intermediate_size"), whole(c, "layers"), whole(c, "heads"), whole(c, "kv_heads"),
            whole(c, "head_dim"), ((Number) c.get("rms_norm_eps")).doubleValue(),
            ((Number) c.get("rope_theta")).doubleValue()));
        Map<String, Tensor> state = new LinkedHashMap<>();
        Expected.map(recorded.get("state")).forEach((name, boxed) -> state.put(name, Expected.tensor(boxed)));
        assertEquals(new ArrayList<>(state.keySet()), new ArrayList<>(net.stateDict().keySet()),
                     "the weight names, in PyTorch's order");
        net.loadStateDict(state);
        return net;
    }

    private static int whole(Map<String, Object> values, String name) {
        return ((Number) values.get(name)).intValue();
    }

    @Test
    void theScoresAreThoseOfPyTorch() {
        SmolLm.Net net = net();
        Expected.assertSame(Expected.tensor(recorded.get("scores")), net.scores(net.hidden(ids, rows, length)), "scores");
        float[] asNumbers = new float[ids.length];
        for (int i = 0; i < ids.length; i++) {
            asNumbers[i] = ids[i];
        }
        Expected.assertSame(Expected.tensor(recorded.get("scores")), net.forward(new Tensor(asNumbers, rows, length)),
                            "scores, with the ids given as a tensor");
        assertThrows(IllegalArgumentException.class, () -> net.forward(new Tensor(asNumbers, asNumbers.length)));
    }

    @Test
    void theLossAndEveryGradientAreThoseOfPyTorch() {
        SmolLm.Net net = net();
        Tensor loss = net.loss(ids, labels, rows, length);
        assertEquals(((Number) recorded.get("loss")).doubleValue(), loss.item(), 1e-5);
        loss.backward();
        Map<String, Object> grads = Expected.map(recorded.get("grads"));
        for (Map.Entry<String, Parameter> entry : net.namedParameters()) {
            Expected.assertSame(Expected.tensor(grads.get(entry.getKey())), entry.getValue().grad(),
                                "gradient of " + entry.getKey());
        }
        assertEquals(grads.size(), net.namedParameters().size());
    }

    @Test
    void fourTrainingStepsGivePyTorchsLosses() {
        SmolLm.Net net = net();
        AdamW optimizer = new AdamW(net.parameters(), 1e-2, 0.9, 0.95, 1e-8, 0.0);
        List<Object> losses = Expected.list(recorded.get("losses"));
        for (int step = 0; step < losses.size(); step++) {
            Tensor loss = net.loss(ids, labels, rows, length);
            optimizer.zeroGrad();
            loss.backward();
            Utils.clipGradNorm(net.parameters(), 1.0);
            optimizer.step();
            double expected = ((Number) losses.get(step)).doubleValue();
            assertEquals(expected, loss.item(), 1e-4 * expected, "the loss of step " + (step + 1));
        }
    }

    @Test
    void itWritesTheTokensPyTorchWrites() {
        SmolLm.Net net = net();
        int[] written = Expected.ints(recorded.get("written"));
        assertArrayEquals(written, net.write(Expected.ints(recorded.get("prompt")), written.length, -1));
        int[] untilEnd = net.write(Expected.ints(recorded.get("prompt")), written.length, written[1]);
        assertEquals(written[1], untilEnd[untilEnd.length - 1], "writing stops after the end token");
    }

    @Test
    void sizesThatDoNotFitAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> new SmolLm.Config(10, 8, 8, 1, 3, 2, 4, 1e-5, 10000.0));
        assertThrows(IllegalArgumentException.class, () -> new SmolLm.Config(10, 8, 8, 1, 2, 2, 3, 1e-5, 10000.0));
        assertEquals(576, SmolLm.Config.smolLm2().hiddenSize());
    }
}
