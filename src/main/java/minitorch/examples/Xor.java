package minitorch.examples;

import minitorch.Tensor;
import minitorch.Torch;
import minitorch.nn.Functional;
import minitorch.nn.Linear;
import minitorch.nn.Module;
import minitorch.optim.Adam;
import minitorch.optim.Optimizer;

/**
 * Example 2: a network with one hidden layer learns XOR ("one or the other, but not both"), which no single line
 * can separate. It shows how a model is written: a class that extends Module, registers its layers and says in
 * forward() how they are used.
 *
 * <p>Run it: {@code ./run.sh Xor}
 */
public final class Xor {
    private Xor() {
    }

    /** Two inputs, 8 hidden numbers, one output. */
    public static final class Net extends Module {
        private final Linear hidden = registerModule("hidden", new Linear(2, 8));
        private final Linear out = registerModule("out", new Linear(8, 1));

        @Override
        public Tensor forward(Tensor x) {
            return out.forward(hidden.forward(x).tanh());
        }
    }

    /** Trains and returns the model's four answers, for the inputs (0,0), (0,1), (1,0), (1,1). */
    public static float[] train(long seed, int steps) {
        Torch.manualSeed(seed);
        Tensor inputs = Torch.tensor(new float[][] {{0, 0}, {0, 1}, {1, 0}, {1, 1}});
        Tensor answers = Torch.tensor(new float[] {0, 1, 1, 0}, 4, 1);
        Net net = new Net();
        Optimizer optimizer = new Adam(net.parameters(), 0.05);
        for (int step = 0; step < steps; step++) {
            Tensor loss = Functional.mseLoss(net.forward(inputs), answers);
            optimizer.zeroGrad();
            loss.backward();
            optimizer.step();
        }
        try (var off = Torch.noGrad()) {
            return net.forward(inputs).data();
        }
    }

    public static void main(String[] args) {
        float[] out = train(0, 500);
        System.out.printf("0 xor 0 = %.3f   0 xor 1 = %.3f   1 xor 0 = %.3f   1 xor 1 = %.3f%n",
                          out[0], out[1], out[2], out[3]);
    }
}
