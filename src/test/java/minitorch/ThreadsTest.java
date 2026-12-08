package minitorch;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicIntegerArray;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/** The shared worker threads: every number of a loop is done exactly once, whatever happens around it. */
class ThreadsTest {
    private int before;

    @BeforeEach
    void rememberTheSetting() {
        before = Threads.count();
        Threads.use(4);
    }

    @AfterEach
    void putTheSettingBack() {
        Threads.use(before);
    }

    private static void assertEachOnce(int n, int smallest) {
        AtomicIntegerArray times = new AtomicIntegerArray(n);
        Threads.parallelFor(n, smallest, (start, end) -> {
            for (int i = start; i < end; i++) {
                times.incrementAndGet(i);
            }
        });
        for (int i = 0; i < n; i++) {
            assertEquals(1, times.get(i), "number " + i + " of " + n);
        }
    }

    @Test
    void everyNumberIsDoneExactlyOnce() {
        for (int n : new int[] {0, 1, 2, 3, 15, 16, 17, 100, 1000, 12345}) {
            assertEachOnce(n, 1);
            assertEachOnce(n, 7);
            assertEachOnce(n, 100_000);  // too small to share out: one go on this thread
        }
    }

    @Test
    void manyShortLoopsOneAfterTheOther() {
        AtomicInteger total = new AtomicInteger();
        for (int loop = 0; loop < 20_000; loop++) {
            Threads.parallelFor(64, 1, (start, end) -> total.addAndGet(end - start));
        }
        assertEquals(20_000 * 64, total.get());
    }

    @Test
    void aLoopAfterALongPauseStillRuns() throws InterruptedException {
        assertEachOnce(1000, 1);
        Thread.sleep(50);  // long enough for the helpers to fall asleep
        assertEachOnce(1000, 1);
    }

    @Test
    void aFailureInAPieceReachesTheCallerAndTheNextLoopWorks() {
        IllegalStateException thrown = assertThrows(IllegalStateException.class, () ->
            Threads.parallelFor(1000, 1, (start, end) -> {
                if (start <= 500 && 500 < end) {
                    throw new IllegalStateException("piece with 500");
                }
            }));
        assertEquals("piece with 500", thrown.getMessage());
        assertThrows(StackOverflowError.class, () ->
            Threads.parallelFor(1000, 1, (start, end) -> {
                throw new StackOverflowError();
            }));
        assertEachOnce(1000, 1);
    }

    @Test
    void aLoopInsideALoopRunsToo() {
        AtomicInteger total = new AtomicInteger();
        Threads.parallelFor(40, 1, (start, end) -> {
            for (int i = start; i < end; i++) {
                Threads.parallelFor(50, 1, (from, to) -> total.addAndGet(to - from));
            }
        });
        assertEquals(40 * 50, total.get());
    }

    @Test
    void twoThreadsCanAskAtTheSameTime() throws InterruptedException {
        AtomicInteger total = new AtomicInteger();
        Runnable asker = () -> {
            for (int loop = 0; loop < 2000; loop++) {
                Threads.parallelFor(100, 1, (start, end) -> total.addAndGet(end - start));
            }
        };
        Thread first = new Thread(asker);
        Thread second = new Thread(asker);
        first.start();
        second.start();
        first.join();
        second.join();
        assertEquals(2 * 2000 * 100, total.get());
    }

    @Test
    void theNumberOfThreadsCanChangeBetweenLoops() {
        for (int threads : new int[] {1, 2, 8, 3, 1, 4}) {
            Threads.use(threads);
            assertEquals(threads, Threads.count());
            assertEachOnce(5000, 1);
        }
        assertThrows(IllegalArgumentException.class, () -> Threads.use(0));
    }
}
