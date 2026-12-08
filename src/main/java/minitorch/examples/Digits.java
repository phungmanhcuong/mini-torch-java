package minitorch.examples;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import minitorch.Tensor;
import minitorch.Torch;
import minitorch.io.Safetensors;
import minitorch.nn.BatchNorm2d;
import minitorch.nn.Conv2d;
import minitorch.nn.Functional;
import minitorch.nn.Linear;
import minitorch.nn.MaxPool2d;
import minitorch.nn.Module;
import minitorch.optim.Adam;
import minitorch.optim.Optimizer;

/**
 * Example 3: a small convolutional network reads handwritten digits. The images are 8 x 8 pixels (data/digits.csv,
 * 1,797 of them); the first 1,437 train the model and the last 360 test it. tools/digits_torch.py is the same
 * program in PyTorch, and the tests compare the two step by step.
 *
 * <p>Run it: {@code ./run.sh Digits}
 */
public final class Digits {
    public static final int TRAIN = 1437;
    public static final int BATCH = 32;

    private Digits() {
    }

    /**
     * Two rounds of "convolution, ReLU, keep the biggest of each 2 x 2 square", the first with a BatchNorm after its
     * convolution; then one Linear layer.
     */
    public static final class Net extends Module {
        /**
         * No bias: BatchNorm takes the mean off again, so a bias before it changes nothing. Its true gradient is 0;
         * what arrives is rounding noise (around 1e-7, bigger than Adam's eps), and Adam turns it into full-size
         * steps.
         */
        private final Conv2d conv1 = registerModule("conv1", new Conv2d(1, 8, 3, 1, 1, false));
        private final BatchNorm2d bn1 = registerModule("bn1", new BatchNorm2d(8));
        private final MaxPool2d pool = registerModule("pool", new MaxPool2d(2));
        private final Conv2d conv2 = registerModule("conv2", new Conv2d(8, 16, 3, 1, 1));
        private final Linear fc = registerModule("fc", new Linear(16 * 2 * 2, 10));

        @Override
        public Tensor forward(Tensor x) {
            Tensor h = pool.forward(bn1.forward(conv1.forward(x)).relu());  // (batch, 8, 4, 4)
            h = pool.forward(conv2.forward(h).relu());                      // (batch, 16, 2, 2)
            return fc.forward(h.flatten(1));                                // (batch, 10): a score for each digit
        }
    }

    /** The images, shape (count, 1, 8, 8) with pixels from 0 to 1, and the digit each one shows. */
    public static final class Data {
        private final Tensor images;
        private final int[] labels;

        public Data(Tensor images, int[] labels) {
            if (images.size(0) != labels.length) {
                throw new IllegalArgumentException(images.size(0) + " images but " + labels.length + " labels");
            }
            this.images = images;
            this.labels = labels;
        }

        public Tensor images() {
            return images;
        }

        /** The digit of each image: this object's own array, so do not change it. */
        public int[] labels() {
            return labels;
        }

        /** The examples from {@code start} (included) to {@code end} (not included). */
        public Data part(int start, int end) {
            return new Data(images.slice(0, start, end), Arrays.copyOfRange(labels, start, end));
        }

        public int size() {
            return labels.length;
        }
    }

    public static Data load(Path file) {
        List<String> lines;
        try {
            lines = Files.readAllLines(file);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        float[] pixels = new float[lines.size() * 64];
        int[] labels = new int[lines.size()];
        for (int row = 0; row < labels.length; row++) {
            String[] values = lines.get(row).split(",", -1);  // -1: empty fields at the end count too
            if (values.length != 65) {
                throw new IllegalArgumentException(file + ", line " + (row + 1) + ": 65 numbers were expected");
            }
            labels[row] = Integer.parseInt(values[0]);
            for (int i = 0; i < 64; i++) {
                pixels[row * 64 + i] = Integer.parseInt(values[i + 1]) / 16f;
            }
        }
        return new Data(new Tensor(pixels, labels.length, 1, 8, 8), labels);
    }

    /**
     * One pass over the training data in batches, in the order given (null: as stored). Returns each step's loss.
     */
    public static float[] epoch(Net net, Optimizer optimizer, Data train, int[] order) {
        if (order != null && order.length != train.size()) {
            throw new IllegalArgumentException("the order names " + order.length + " examples, the data has "
                                               + train.size());
        }
        net.train();
        float[] losses = new float[(train.size() + BATCH - 1) / BATCH];
        for (int step = 0; step < losses.length; step++) {
            int start = step * BATCH;
            int end = Math.min(train.size(), start + BATCH);
            Data batch = order == null ? train.part(start, end) : pick(train, Arrays.copyOfRange(order, start, end));
            Tensor loss = Functional.crossEntropy(net.forward(batch.images()), batch.labels());
            optimizer.zeroGrad();
            loss.backward();
            optimizer.step();
            losses[step] = loss.item();
        }
        return losses;
    }

    private static Data pick(Data data, int[] rows) {
        int[] labels = new int[rows.length];
        for (int i = 0; i < rows.length; i++) {
            labels[i] = data.labels()[rows[i]];
        }
        return new Data(data.images().indexSelect(0, rows), labels);
    }

    /** How many images the model reads right, in test mode and without gradients. The model's mode is put back. */
    public static int right(Net net, Data data) {
        boolean wasTraining = net.isTraining();
        net.eval();
        int right = 0;
        try (var off = Torch.noGrad()) {
            int[] guesses = net.forward(data.images()).argmax(-1);
            for (int i = 0; i < guesses.length; i++) {
                right += guesses[i] == data.labels()[i] ? 1 : 0;
            }
        } finally {
            net.train(wasTraining);
        }
        return right;
    }

    /** Trains for 5 passes and prints the result; with a file name as argument, also saves the weights there. */
    public static void main(String[] args) {
        Data all = load(Path.of("data", "digits.csv"));
        Data train = all.part(0, TRAIN);
        Data test = all.part(TRAIN, all.size());
        Torch.manualSeed(0);
        Net net = new Net();
        Optimizer optimizer = new Adam(net.parameters(), 0.01);
        long began = System.nanoTime();
        for (int epoch = 1; epoch <= 5; epoch++) {
            float[] losses = epoch(net, optimizer, train, Torch.randperm(train.size()));
            int right = right(net, test);
            System.out.printf("epoch %d: last loss %.4f, test %d of %d right (%.1f%%)%n", epoch,
                              losses[losses.length - 1], right, test.size(), 100.0 * right / test.size());
        }
        System.out.printf("trained in %.1f seconds%n", (System.nanoTime() - began) / 1e9);
        if (args.length > 0) {
            Safetensors.save(net.stateDict(), Path.of(args[0]));
            System.out.println("weights saved to " + args[0]);
        }
    }
}
