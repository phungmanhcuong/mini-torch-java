package minitorch.examples;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.io.Json;
import minitorch.io.Safetensors;
import minitorch.nn.Parameter;
import minitorch.nn.Utils;
import minitorch.optim.AdamW;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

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

    /**
     * The check program for the real model, run on the tiny one: a model folder and a reference file are written
     * from the PyTorch values, and the check must pass; with one loss or one score changed, it must fail.
     */
    @Test
    void theCheckProgramPassesOnPyTorchsValuesAndFailsOnChangedOnes(@TempDir Path folder) throws IOException {
        Map<String, Object> c = Expected.map(recorded.get("config"));
        Files.writeString(folder.resolve("config.json"), "{\"vocab_size\":" + whole(c, "vocab_size")
            + ",\"hidden_size\":" + whole(c, "hidden_size") + ",\"intermediate_size\":" + whole(c, "intermediate_size")
            + ",\"num_hidden_layers\":" + whole(c, "layers") + ",\"num_attention_heads\":" + whole(c, "heads")
            + ",\"num_key_value_heads\":" + whole(c, "kv_heads") + ",\"rms_norm_eps\":" + c.get("rms_norm_eps")
            + ",\"rope_theta\":" + c.get("rope_theta") + "}");
        Safetensors.save(net().stateDict(), folder.resolve("model.safetensors"));
        assertEquals(net().config(), SmolLm.Config.read(folder.resolve("config.json")), "head_dim follows from the sizes");

        int[] prompt = Expected.ints(recorded.get("prompt"));
        Tensor scores = Expected.tensor(recorded.get("scores"));
        int vocab = scores.size(2);
        float[] last = java.util.Arrays.copyOfRange(scores.data(), (prompt.length - 1) * vocab, prompt.length * vocab);
        List<Integer> best = new ArrayList<>();
        for (int i = 0; i < vocab; i++) {
            best.add(i);
        }
        best.sort((a, b) -> Float.compare(last[b], last[a]));
        StringBuilder topIds = new StringBuilder();
        StringBuilder topScores = new StringBuilder();
        for (int i = 0; i < 8; i++) {
            topIds.append(i == 0 ? "" : ",").append(best.get(i));
            topScores.append(i == 0 ? "" : ",").append(last[best.get(i)]);
        }
        String batch = "{\"rows\":" + rows + ",\"length\":" + length + ",\"ids\":" + java.util.Arrays.toString(ids)
            + ",\"labels\":" + java.util.Arrays.toString(labels) + "}";
        List<Object> losses = Expected.list(recorded.get("losses"));
        String reference = "{\"lr\":0.01,\"new_tokens\":5,\"end_id\":-1,\"prompts\":[" + java.util.Arrays.toString(prompt)
            + "],\"top\":[{\"ids\":[" + topIds + "],\"old\":[" + topScores + "],\"torch\":[" + topScores + "]}],\"written\":["
            + java.util.Arrays.toString(Expected.ints(recorded.get("written"))) + "],\"batches\":[" + batch + "," + batch
            + "," + batch + "," + batch + "],\"old_losses\":" + losses + ",\"torch_losses\":" + losses + "}";
        Path good = folder.resolve("reference.json");
        Files.writeString(good, reference);
        assertTrue(SmolLmCheck.run(folder, folder, good, 2));

        Path wrongLoss = folder.resolve("wrong-loss.json");
        Files.writeString(wrongLoss, reference.replace("\"old_losses\":[", "\"old_losses\":[1"));  // 17.6 becomes 117.6
        assertFalse(SmolLmCheck.run(folder, folder, wrongLoss, 2));
        Path wrongText = folder.resolve("wrong-text.json");
        Files.writeString(wrongText, reference.replace("\"written\":[[", "\"written\":[[1,"));
        assertFalse(SmolLmCheck.run(folder, folder, wrongText, 2));
        Files.writeString(folder.resolve("config.json"), "{\"vocab_size\":37.5}");
        assertThrows(IllegalArgumentException.class, () -> SmolLm.Config.read(folder.resolve("config.json")));
        assertThrows(java.io.UncheckedIOException.class, () -> SmolLm.Config.read(folder.resolve("missing.json")));
    }

    @Test
    void sizesThatDoNotFitAreRefused() {
        assertThrows(IllegalArgumentException.class, () -> new SmolLm.Config(10, 8, 8, 1, 3, 2, 4, 1e-5, 10000.0));
        assertThrows(IllegalArgumentException.class, () -> new SmolLm.Config(10, 8, 8, 1, 2, 2, 3, 1e-5, 10000.0));
        assertEquals(576, SmolLm.Config.smolLm2().hiddenSize());
    }
}
