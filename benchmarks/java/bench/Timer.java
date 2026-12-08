package bench;

import java.util.Locale;

/**
 * Times one piece of work the same way for every engine: 3 seconds of warm-up (Java compiles hot code while it runs,
 * so the first passes are slow), then 5 runs of at least 1 second each. A run's number is seconds per pass.
 */
final class Timer {
    static final int RUNS = 5;

    private Timer() {
    }

    /** Prints one line of JSON: the engine, the case, the threads and the seconds per pass of each run. */
    static void time(String engine, String name, int threads, Runnable work) {
        long warmUntil = System.nanoTime() + 3_000_000_000L;
        int warm = 0;
        do {
            work.run();
            warm++;
        } while (System.nanoTime() < warmUntil || warm < 3);
        StringBuilder runs = new StringBuilder();
        for (int run = 0; run < RUNS; run++) {
            long start = System.nanoTime();
            int passes = 0;
            do {
                work.run();
                passes++;
            } while (System.nanoTime() - start < 1_000_000_000L);
            double seconds = (System.nanoTime() - start) / 1e9 / passes;
            runs.append(run == 0 ? "" : ",").append(String.format(Locale.ROOT, "%.9f", seconds));
        }
        System.out.println("{\"engine\":\"" + engine + "\",\"case\":\"" + name + "\",\"threads\":" + threads
                           + ",\"runs\":[" + runs + "]}");
    }
}
