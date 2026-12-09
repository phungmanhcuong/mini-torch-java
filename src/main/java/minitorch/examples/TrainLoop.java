package minitorch.examples;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import minitorch.Generator;
import minitorch.Tensor;
import minitorch.Torch;
import minitorch.data.DataLoader;
import minitorch.data.Datasets;
import minitorch.data.Subset;
import minitorch.data.TensorDataset;
import minitorch.io.Checkpoint;
import minitorch.nn.Functional;
import minitorch.nn.Linear;
import minitorch.nn.ReLU;
import minitorch.nn.Sequential;
import minitorch.nn.Utils;
import minitorch.optim.AdamW;
import minitorch.optim.CosineAnnealingLR;
import minitorch.optim.LRScheduler;
import minitorch.optim.LinearLR;
import minitorch.optim.Optimizer;
import minitorch.optim.SequentialLR;

/**
 * Example 5: a whole training program, as one is written in PyTorch. The data is split into a training and a
 * validation part ({@link Datasets#randomSplit}), handed out in shuffled batches by a {@link DataLoader}, the model
 * learns with {@link AdamW}, a warm-up followed by a cosine schedule ({@link SequentialLR}), and clipped gradients,
 * and after every epoch the whole state goes into a {@link Checkpoint}. Started again with the same file, the program
 * goes on where it stopped and ends with exactly the numbers of a run that never stopped: the loader's order comes
 * from a generator restarted from the seed plus the epoch, so it needs no state of its own in the file.
 *
 * <p>Run it: {@code ./run.sh TrainLoop [checkpoint file]} (run it twice with a file: the second run goes on from it)
 */
public final class TrainLoop {
    private static final int SEED = 0;
    private static final int WARMUP = 3;

    private TrainLoop() {
    }

    /**
     * Trains until {@code epochs} epochs are done and returns the validation loss after each epoch trained in this
     * call. With a checkpoint file that exists, it starts from there; with any file, it saves the state after every
     * epoch; {@code stopAfter} ends this call early after that many epochs (to show stopping and going on).
     */
    public static List<Float> train(int epochs, Path checkpoint, int stopAfter) {
        Torch.manualSeed(SEED);
        Tensor x = Torch.randn(200, 4);
        Tensor y = x.matmul(Torch.tensor(new float[] {1.5f, -2f, 0.5f, 1f}, 4, 1)).relu().add(0.3f);
        List<Subset> parts = Datasets.randomSplit(new TensorDataset(x, y), new double[] {0.8, 0.2},
                                                  new Generator(SEED));
        Generator order = new Generator();
        DataLoader train = DataLoader.builder(parts.get(0)).batchSize(16).shuffle(true).generator(order).build();
        DataLoader validation = new DataLoader(parts.get(1), 40);

        Sequential model = new Sequential(new Linear(4, 32), new ReLU(), new Linear(32, 1));
        Optimizer optimizer = new AdamW(model.parameters(), 0.02);
        LRScheduler schedule = new SequentialLR(optimizer, List.of(new LinearLR(optimizer, 0.1, 1.0, WARMUP),
                                                                    new CosineAnnealingLR(optimizer, epochs - WARMUP)),
                                                new int[] {WARMUP});
        int start = 0;
        if (checkpoint != null && Files.exists(checkpoint)) {
            Map<String, Object> saved = Checkpoint.load(checkpoint);
            model.loadStateDict(Checkpoint.tensors(saved.get("model")));
            optimizer.loadStateDict(Checkpoint.map(saved.get("optimizer")));
            schedule.loadStateDict(Checkpoint.map(saved.get("scheduler")));
            start = ((Number) saved.get("epoch")).intValue();
        }
        List<Float> losses = new ArrayList<>();
        for (int epoch = start; epoch < epochs && epoch < start + stopAfter; epoch++) {
            order.manualSeed(SEED + epoch);  // this epoch's order, whether or not the run was stopped before
            model.train();
            for (Tensor[] batch : train) {
                optimizer.zeroGrad();
                Functional.mseLoss(model.forward(batch[0]), batch[1]).backward();
                Utils.clipGradNorm(model.parameters(), 1.0);
                optimizer.step();
            }
            schedule.step();
            losses.add(validate(model, validation));
            if (checkpoint != null) {
                Map<String, Object> state = new LinkedHashMap<>();
                state.put("model", model.stateDict());
                state.put("optimizer", optimizer.stateDict());
                state.put("scheduler", schedule.stateDict());
                state.put("epoch", epoch + 1);
                Checkpoint.save(state, checkpoint);
            }
        }
        return losses;
    }

    private static float validate(Sequential model, DataLoader validation) {
        model.eval();
        float total = 0;
        int count = 0;
        try (var off = Torch.noGrad()) {
            for (Tensor[] batch : validation) {
                total += Functional.mseLoss(model.forward(batch[0]), batch[1]).item() * batch[0].size(0);
                count += batch[0].size(0);
            }
        }
        return total / count;
    }

    public static void main(String[] args) {
        Path file = args.length > 0 ? Path.of(args[0]) : null;
        List<Float> losses = train(20, file, file == null ? 20 : 10);
        for (float loss : losses) {
            System.out.printf("validation loss %.5f%n", loss);
        }
    }
}
