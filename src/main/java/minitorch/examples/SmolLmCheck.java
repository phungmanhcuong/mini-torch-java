package minitorch.examples;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import minitorch.Tensor;
import minitorch.Threads;
import minitorch.Torch;
import minitorch.io.Json;
import minitorch.io.Safetensors;
import minitorch.nn.Utils;
import minitorch.optim.AdamW;

/**
 * Runs the real SmolLM2 on this library and compares it with two other programs: small-llm-json-cpu's own engine and
 * real PyTorch. Their numbers are in a reference file, made by tools/smollm_reference.py and tools/smollm_torch.py.
 *
 * <pre>
 * java -Xmx16g -cp target/classes minitorch.examples.SmolLmCheck TRAINED_DIR PRETRAINED_DIR REFERENCE.json THREADS
 * </pre>
 *
 * Check 1, with the trained model: for each test message, the 8 highest scores for the next token are the same
 * (within 1 part in 10,000 of the biggest score), and the model writes the same tokens.
 * Check 2, with the pretrained model: the loss of the first training step is the same within 1 part in 10,000, and
 * of the later steps within 1 part in 1,000. (Each step's rounding feeds the next, so correct programs drift apart
 * slowly: by step 6 the two other programs differ from each other by 5 parts in 10,000. The check prints that gap.)
 * It prints one line per check and ends with "SMOLLM CHECK PASSED" or "SMOLLM CHECK FAILED" (exit code 1).
 */
public final class SmolLmCheck {
    private static final double CLOSE = 1e-4;
    private static final double CLOSE_AFTER_DRIFT = 1e-3;

    private SmolLmCheck() {
    }

    public static void main(String[] args) {
        int threads = Integer.parseInt(args[3]);
        Threads.use(threads);
        if (!run(Path.of(args[0]), Path.of(args[1]), Path.of(args[2]), threads)) {
            System.exit(1);
        }
    }

    /** Both checks; prints a line for each message and step, then the verdict. True when everything matched. */
    static boolean run(Path trained, Path pretrained, Path referenceFile, int threads) {
        Map<String, Object> reference = map(Json.parse(read(referenceFile)));
        boolean good = sameScoresAndText(load(trained), reference);
        good &= sameTraining(load(pretrained), reference, threads);
        System.out.println(good ? "SMOLLM CHECK PASSED" : "SMOLLM CHECK FAILED");
        return good;
    }

    /** The model of a folder with config.json and model.safetensors. Every weight name must fit. */
    static SmolLm.Net load(Path folder) {
        long start = System.nanoTime();
        SmolLm.Net net = new SmolLm.Net(SmolLm.Config.read(folder.resolve("config.json")));
        net.loadStateDict(Safetensors.load(folder.resolve("model.safetensors")));
        System.out.printf(Locale.ROOT, "loaded %s: %d weight tables, %.1f s%n", folder.getFileName(),
                          net.parameters().size(), (System.nanoTime() - start) / 1e9);
        return net;
    }

    private static boolean sameScoresAndText(SmolLm.Net net, Map<String, Object> reference) {
        List<Object> prompts = list(reference.get("prompts"));
        List<Object> tops = list(reference.get("top"));
        List<Object> written = list(reference.get("written"));
        int endId = whole(reference.get("end_id"));
        int newTokens = whole(reference.get("new_tokens"));
        boolean good = true;
        for (int p = 0; p < prompts.size(); p++) {
            int[] prompt = ints(prompts.get(p));
            float[] scores;
            try (var off = Torch.noGrad()) {
                Tensor last = net.hidden(prompt, 1, prompt.length).slice(1, prompt.length - 1, prompt.length);
                scores = net.scores(last).data();
            }
            Map<String, Object> top = map(tops.get(p));
            int[] ids = ints(top.get("ids"));
            double worst = 0;
            for (String other : List.of("old", "torch")) {
                if (top.get(other) == null) {
                    continue;
                }
                double[] theirs = doubles(top.get(other));
                for (int i = 0; i < ids.length; i++) {
                    worst = Math.max(worst, Math.abs(scores[ids[i]] - theirs[i]) / Math.abs(theirs[0]));
                }
            }
            int[] ours = net.write(prompt, newTokens, endId);
            boolean sameText = Arrays.equals(ours, ints(written.get(p)));
            boolean ok = worst <= CLOSE && sameText;
            good &= ok;
            System.out.printf(Locale.ROOT, "message %d: top-8 scores differ by at most %.1e of the biggest; written "
                              + "tokens %s  %s%n", p + 1, worst, sameText ? "the same" : "DIFFERENT " + Arrays.toString(ours),
                              ok ? "ok" : "FAILED");
        }
        return good;
    }

    private static boolean sameTraining(SmolLm.Net net, Map<String, Object> reference, int threads) {
        AdamW optimizer = new AdamW(net.parameters(), ((Number) reference.get("lr")).doubleValue(), 0.9, 0.95, 1e-8,
                                    0.0);
        List<Object> batches = list(reference.get("batches"));
        boolean good = true;
        StringBuilder seconds = new StringBuilder();
        net.train();
        for (int step = 0; step < batches.size(); step++) {
            Map<String, Object> batch = map(batches.get(step));
            long start = System.nanoTime();
            Tensor loss = net.loss(ints(batch.get("ids")), ints(batch.get("labels")), whole(batch.get("rows")),
                                   whole(batch.get("length")));
            optimizer.zeroGrad();
            loss.backward();
            Utils.clipGradNorm(net.parameters(), 1.0);
            optimizer.step();
            double took = (System.nanoTime() - start) / 1e9;
            seconds.append(step == 0 ? "" : ",").append(String.format(Locale.ROOT, "%.3f", took));
            StringBuilder line = new StringBuilder(String.format(Locale.ROOT, "step %d: loss %.6f (%.2f s)", step + 1,
                                                                 loss.item(), took));
            for (String other : List.of("old_losses", "torch_losses")) {
                if (reference.get(other) == null) {
                    continue;
                }
                double theirs = doubles(reference.get(other))[step];
                double off = Math.abs(loss.item() - theirs) / theirs;
                boolean ok = off <= (step == 0 ? CLOSE : CLOSE_AFTER_DRIFT);
                good &= ok;
                line.append(String.format(Locale.ROOT, "  %s %.6f, off by %.1e%s", other.replace("_losses", ""), theirs,
                                          off, ok ? "" : " FAILED"));
            }
            if (reference.get("old_losses") != null && reference.get("torch_losses") != null) {
                double old = doubles(reference.get("old_losses"))[step];
                double torch = doubles(reference.get("torch_losses"))[step];
                line.append(String.format(Locale.ROOT, "  (old and torch differ by %.1e)", Math.abs(old - torch) / torch));
            }
            System.out.println(line);
        }
        System.out.println("{\"engine\":\"mini-torch-java\",\"case\":\"smollm2_training_step\",\"threads\":" + threads
                           + ",\"runs\":[" + seconds + "]}");
        return good;
    }

    private static String read(Path file) {
        try {
            return Files.readString(file);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> map(Object value) {
        return (Map<String, Object>) value;
    }

    @SuppressWarnings("unchecked")
    private static List<Object> list(Object value) {
        return (List<Object>) value;
    }

    private static int whole(Object value) {
        return ((Number) value).intValue();
    }

    private static int[] ints(Object values) {
        return list(values).stream().mapToInt(SmolLmCheck::whole).toArray();
    }

    private static double[] doubles(Object values) {
        return list(values).stream().mapToDouble(value -> ((Number) value).doubleValue()).toArray();
    }
}
