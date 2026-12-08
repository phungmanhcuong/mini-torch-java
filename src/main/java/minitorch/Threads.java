package minitorch;

import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.locks.LockSupport;

/**
 * The worker threads that the big loops share (the matrix multiply, the optimizer). PyTorch sets the number
 * of threads with torch.set_num_threads; {@link #use} is the same setting. One per CPU core by default.
 *
 * <p>How a loop is shared out: it is cut into pieces, and every thread, the calling one too, takes the next piece
 * that nobody has taken until none is left. A helper thread that has nothing to do keeps looking for a fraction of a
 * millisecond before it goes to sleep. A training step is thousands of short loops one after the other; with
 * helpers that are still awake, each loop starts at once instead of waiting for threads to wake up.
 */
public final class Threads {
    /** A piece of a loop: the numbers from start (included) to end (not included). */
    public interface Range {
        void run(int start, int end);
    }

    /** The fewest numbers a thread gets in a simple loop: smaller loops run in one go, on the calling thread. */
    public static final int PIECE = 1 << 15;

    private static final long AWAKE_NANOS = 200_000;  // how long an idle helper keeps looking for work

    private static int count = Runtime.getRuntime().availableProcessors();
    private static Team team;  // made when the first loop needs it

    private Threads() {
    }

    /** Use this many threads from now on. */
    public static synchronized void use(int threads) {
        if (threads < 1) {
            throw new IllegalArgumentException("threads must be at least 1");
        }
        if (threads != count) {
            if (team != null) {
                team.stop();
                team = null;
            }
            count = threads;
        }
    }

    public static synchronized int count() {
        return count;
    }

    /**
     * Runs body on pieces of 0..n, several at once, and returns when every piece is done. A piece has at least
     * {@code smallest} numbers, so tiny loops run here, in one go, without the cost of handing out work. There are up
     * to 4 pieces per thread: a thread that finishes early takes another piece, so one slow core (another program
     * may be using it) does not hold everyone up. A loop started from inside another loop's piece, or while another
     * thread's loop is being shared out, runs in one go on the thread that asked.
     */
    public static void parallelFor(int n, int smallest, Range body) {
        int pieces;
        Team helpers;
        synchronized (Threads.class) {
            pieces = Math.min(4 * count, Math.max(1, n / Math.max(1, smallest)));
            if (count == 1) {
                pieces = 1;
            }
            if (pieces > 1 && team == null) {
                team = new Team(count - 1);
            }
            helpers = team;
        }
        if (pieces <= 1 || !helpers.run(new Job(body, n, pieces))) {
            body.run(0, n);
        }
    }

    /** One loop being shared out: who takes which piece, and how many pieces are done. */
    private static final class Job {
        private volatile Range body;  // let go of when the loop is done, with everything it holds on to
        private final int n;
        private final int pieces;
        private final Thread owner = Thread.currentThread();
        private final AtomicInteger next = new AtomicInteger();
        private final AtomicInteger done = new AtomicInteger();
        private volatile Throwable failure;

        Job(Range body, int n, int pieces) {
            this.body = body;
            this.n = n;
            this.pieces = pieces;
        }

        /** Takes pieces until none is left. Every thread that helps with the loop runs this. */
        void work() {
            for (int piece = next.getAndIncrement(); piece < pieces; piece = next.getAndIncrement()) {
                try {
                    body.run((int) ((long) n * piece / pieces), (int) ((long) n * (piece + 1) / pieces));
                } catch (RuntimeException | Error e) {
                    failure = e;
                } finally {
                    if (done.incrementAndGet() == pieces) {
                        LockSupport.unpark(owner);  // the owner may be asleep, waiting for this last piece
                    }
                }
            }
        }

        boolean finished() {
            return done.get() == pieces;
        }

        /** Called by the owner when every piece is done: a helper may remember this loop for a while. */
        void letGo() {
            body = null;
        }
    }

    /** The helper threads. With the thread that calls {@link #parallelFor}, they are {@code count} threads. */
    private static final class Team {
        private final Helper[] helpers;
        private final AtomicBoolean busy = new AtomicBoolean();  // one loop at a time
        private volatile Job job;  // the loop to help with, or null
        private volatile boolean stopped;

        Team(int size) {
            helpers = new Helper[size];
            for (int i = 0; i < size; i++) {
                helpers[i] = new Helper(this, i);
                helpers[i].start();
            }
        }

        /** Shares the loop out and waits for it. False, with nothing done, if this team is already at work. */
        boolean run(Job loop) {
            if (!busy.compareAndSet(false, true)) {
                return false;
            }
            try {
                job = loop;
                for (Helper helper : helpers) {
                    if (helper.asleep) {
                        LockSupport.unpark(helper);
                    }
                }
                loop.work();
                long awakeUntil = System.nanoTime() + AWAKE_NANOS;
                while (!loop.finished()) {  // helpers are still on their last pieces
                    if (System.nanoTime() < awakeUntil) {
                        Thread.onSpinWait();
                    } else {
                        LockSupport.parkNanos(loop, 1_000_000);
                    }
                }
                job = null;
                loop.letGo();
            } finally {
                busy.set(false);
            }
            Throwable failure = loop.failure;
            if (failure instanceof Error) {
                throw (Error) failure;
            }
            if (failure != null) {
                throw (RuntimeException) failure;
            }
            return true;
        }

        void stop() {
            stopped = true;
            for (Helper helper : helpers) {
                LockSupport.unpark(helper);
            }
        }
    }

    /** A helper thread: works on each new loop of its team, stays awake a little while, then sleeps. */
    private static final class Helper extends Thread {
        private final Team team;
        private volatile boolean asleep;

        Helper(Team team, int number) {
            super("minitorch-helper-" + number);
            this.team = team;
            setDaemon(true);
        }

        @Override
        public void run() {
            Job last = null;  // the loop this helper worked on last: it is done, or other threads have all its pieces
            long idleSince = System.nanoTime();
            while (!team.stopped) {
                Job loop = team.job;
                if (loop != null && loop != last) {
                    last = loop;
                    loop.work();
                    idleSince = System.nanoTime();
                } else if (System.nanoTime() - idleSince < AWAKE_NANOS) {
                    Thread.onSpinWait();
                } else {
                    asleep = true;  // said first, checked second: a loop published in between is not missed
                    Job now = team.job;
                    if ((now == null || now == last) && !team.stopped) {
                        LockSupport.park(team);
                    }
                    asleep = false;
                }
            }
        }
    }
}
