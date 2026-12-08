package minitorch.examples;

import java.util.List;

import minitorch.Tensor;
import minitorch.Torch;
import minitorch.nn.Functional;
import minitorch.nn.Parameter;
import minitorch.optim.Optimizer;
import minitorch.optim.SGD;

/**
 * Example 1: find the line through some points. The smallest training loop there is: two weights (the slope w and
 * the height b of y = w * x + b), a loss, backward(), and a step. The same program in PyTorch is in the README.
 *
 * <p>Run it: {@code ./run.sh FitLine}
 */
public final class FitLine {
    private FitLine() {
    }

    /** Trains and returns {w, b}: they should end up near 2 and 1. */
    public static float[] fit(int steps) {
        Tensor x = Torch.tensor(new float[] {-2f, -1f, 0f, 1f, 2f, 3f}, 6, 1);
        Tensor y = x.mul(2f).add(1f);  // the points lie on y = 2x + 1; training has to find the 2 and the 1
        Parameter w = new Parameter(Torch.zeros(1));
        Parameter b = new Parameter(Torch.zeros(1));
        Optimizer optimizer = new SGD(List.of(w, b), 0.05);
        for (int step = 0; step < steps; step++) {
            Tensor loss = Functional.mseLoss(x.mul(w).add(b), y);
            optimizer.zeroGrad();
            loss.backward();
            optimizer.step();
        }
        return new float[] {w.item(), b.item()};
    }

    public static void main(String[] args) {
        float[] line = fit(200);
        System.out.printf("y = %.3f * x + %.3f   (the points were made with y = 2 * x + 1)%n", line[0], line[1]);
    }
}
