package bench;

import java.nio.file.Path;
import java.util.List;

import minitorch.Tensor;
import minitorch.Threads;
import minitorch.Torch;
import minitorch.examples.Digits;
import minitorch.nn.Conv2d;
import minitorch.nn.Functional;
import minitorch.nn.LayerNorm;
import minitorch.nn.Linear;
import minitorch.optim.Adam;

/**
 * The benchmark of mini-torch-java: the same pieces of work as benchmarks/bench_torch.py does in PyTorch, with the
 * same shapes.   java -cp target/classes:benchmarks/java bench.Bench THREADS [CASE ...]
 */
public final class Bench {
    private Bench() {
    }

    public static void main(String[] args) {
        int threads = Integer.parseInt(args[0]);
        List<String> only = List.of(args).subList(1, args.length);
        Threads.use(threads);
        Torch.manualSeed(0);
        run(only, threads, "matmul_512", matmul(512, 512, 512));
        run(only, threads, "matmul_2048x576", matmul(2048, 576, 576));
        Linear linear = new Linear(576, 576);
        Tensor rows = Torch.randn(2048, 576);
        run(only, threads, "linear_forward_backward", () -> {
            linear.zeroGrad();
            linear.forward(rows).sum().backward();
        });
        Conv2d conv = new Conv2d(16, 32, 3, 1, 1);
        Tensor images = Torch.randn(32, 16, 32, 32);
        run(only, threads, "conv2d_forward_backward", () -> {
            conv.zeroGrad();
            conv.forward(images).sum().backward();
        });
        Tensor scores = Torch.randn(64, 4096).requiresGrad(true);
        Tensor weights = Torch.randn(64, 4096);
        int[] targets = new int[64];
        for (int i = 0; i < targets.length; i++) {
            targets[i] = i * 61 % 4096;
        }
        run(only, threads, "softmax_forward_backward", () -> {
            scores.zeroGrad();
            scores.softmax(-1).mul(weights).sum().backward();
        });
        run(only, threads, "cross_entropy_forward_backward", () -> {
            scores.zeroGrad();
            Functional.crossEntropy(scores, targets).backward();
        });
        LayerNorm norm = new LayerNorm(4096);
        run(only, threads, "layer_norm_forward_backward", () -> {
            scores.zeroGrad();
            norm.zeroGrad();
            norm.forward(scores).mul(weights).sum().backward();
        });
        Digits.Data all = Digits.load(Path.of("data", "digits.csv"));
        Digits.Data train = all.part(0, Digits.TRAIN);
        Digits.Data batch = train.part(0, Digits.BATCH);
        Digits.Net net = new Digits.Net();
        Adam optimizer = new Adam(net.parameters(), 0.01);
        run(only, threads, "digits_training_step", () -> {
            Tensor loss = Functional.crossEntropy(net.forward(batch.images()), batch.labels());
            optimizer.zeroGrad();
            loss.backward();
            optimizer.step();
        });
        run(only, threads, "digits_training_225_steps", () -> {
            Digits.Net fresh = new Digits.Net();
            Adam adam = new Adam(fresh.parameters(), 0.01);
            for (int epoch = 0; epoch < 5; epoch++) {
                Digits.epoch(fresh, adam, train, null);
            }
        });
    }

    private static Runnable matmul(int m, int k, int n) {
        Tensor a = Torch.randn(m, k);
        Tensor b = Torch.randn(k, n);
        return () -> a.matmul(b);
    }

    private static void run(List<String> only, int threads, String name, Runnable work) {
        if (only.isEmpty() || only.contains(name)) {
            Timer.time("mini-torch-java", name, threads, work);
        }
    }
}
