package bench;

import java.util.Random;

import smalljson.math.Matrix;
import smalljson.math.Tensor;
import smalljson.math.Threads;
import smalljson.parts.layers.Functions;
import smalljson.parts.layers.Parameter;

/**
 * The same matrix products and the same Linear layer in the engine that mini-torch-java started from: the Java half
 * of small-llm-json-cpu. It shows whether making the engine general made it slower.
 *   java -cp OLD/math/target/classes:OLD/llm/target/classes:benchmarks/java bench.OldEngineBench THREADS
 */
public final class OldEngineBench {
    private OldEngineBench() {
    }

    public static void main(String[] args) {
        int threads = Integer.parseInt(args[0]);
        Threads.use(threads);
        Random random = new Random(0);
        time(threads, "matmul_512", matmul(random, 512, 512, 512));
        time(threads, "matmul_2048x576", matmul(random, 2048, 576, 576));
        Parameter weight = new Parameter(numbers(random, 576 * 576), 576, 576);
        Tensor rows = new Tensor(numbers(random, 2048 * 576), 2048, 576);
        time(threads, "linear_forward_backward", () -> {  // the old Linear has no bias; the product is the work
            weight.clearGrad();
            Functions.linear(rows, weight).sum().backward();
        });
    }

    private static Runnable matmul(Random random, int m, int k, int n) {
        Matrix a = new Matrix(numbers(random, m * k), m, k);
        Matrix b = new Matrix(numbers(random, k * n), k, n);
        return () -> a.times(b);
    }

    private static float[] numbers(Random random, int count) {
        float[] data = new float[count];
        for (int i = 0; i < count; i++) {
            data[i] = (float) random.nextGaussian();
        }
        return data;
    }

    private static void time(int threads, String name, Runnable work) {
        Timer.time("small-llm-json-cpu (Java)", name, threads, work);
    }
}
