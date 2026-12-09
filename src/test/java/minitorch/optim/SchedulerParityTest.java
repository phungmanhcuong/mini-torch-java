package minitorch.optim;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.fail;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

import minitorch.Expected;
import minitorch.Tensor;
import minitorch.nn.Parameter;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/**
 * Every learning-rate schedule against real PyTorch (parity/optim/schedulers.json): on an optimizer with two groups,
 * each group's rate, get_last_lr() and momentum must be PyTorch's when the schedule is made and after each of 14
 * steps. Also four training runs with a schedule, weight by weight, and stopping and resuming.
 */
class SchedulerParityTest {
    private static final Map<String, Function<Optimizer, LRScheduler>> SCHEDULES = new LinkedHashMap<>();
    private static final Map<String, Function<Parity.Problem, Optimizer>> TRAINED = new LinkedHashMap<>();

    static {
        SCHEDULES.put("step", o -> new StepLR(o, 3, 0.5));
        SCHEDULES.put("multistep", o -> new MultiStepLR(o, new int[] {2, 5, 5, 9}, 0.5));
        SCHEDULES.put("constant", o -> new ConstantLR(o, 0.25, 4));
        SCHEDULES.put("constant_default", ConstantLR::new);
        SCHEDULES.put("linear", o -> new LinearLR(o, 0.1, 1.0, 6));
        SCHEDULES.put("linear_default", LinearLR::new);
        SCHEDULES.put("linear_down", o -> new LinearLR(o, 1.0, 0.2, 20));
        SCHEDULES.put("exponential", o -> new ExponentialLR(o, 0.9));
        SCHEDULES.put("cosine", o -> new CosineAnnealingLR(o, 5));
        SCHEDULES.put("cosine_eta_min", o -> new CosineAnnealingLR(o, 20, 0.01));
        SCHEDULES.put("warm_restarts", o -> new CosineAnnealingWarmRestarts(o, 4));
        SCHEDULES.put("warm_restarts_longer", o -> new CosineAnnealingWarmRestarts(o, 3, 2, 0.001));
        SCHEDULES.put("lambda", o -> new LambdaLR(o, epoch -> Math.pow(0.9, epoch)));
        SCHEDULES.put("lambda_per_group", o -> new LambdaLR(o, List.of(epoch -> 1.0 / (1 + epoch), epoch -> 0.5)));
        SCHEDULES.put("multiplicative", o -> new MultiplicativeLR(o, epoch -> epoch % 2 != 0 ? 0.95 : 0.5));
        SCHEDULES.put("polynomial", o -> new PolynomialLR(o, 6, 2.0));
        SCHEDULES.put("polynomial_default", PolynomialLR::new);
        SCHEDULES.put("onecycle", o -> new OneCycleLR(o, 1.0, 14));
        SCHEDULES.put("onecycle_adam", o -> new OneCycleLR(o, new double[] {0.5, 0.2}, 20, 0.4, "linear", true, 0.7,
                                                           0.9, 10.0, 100.0, true));
        SCHEDULES.put("onecycle_three_phase", o -> new OneCycleLR(o, new double[] {1.0}, 14, 0.3, "cos", true, 0.85,
                                                                  0.95, 25.0, 1e4, true));
        SCHEDULES.put("onecycle_fixed_momentum", o -> new OneCycleLR(o, new double[] {1.0}, 30, 0.3, "cos", false,
                                                                     0.85, 0.95, 25.0, 1e4, false));
        SCHEDULES.put("plateau", o -> new ReduceLROnPlateau(o, "min", 0.1, 1));
        SCHEDULES.put("plateau_max", o -> new ReduceLROnPlateau(o, "max", 0.5, 2, 0.5, "abs", 2, 0.02, 1e-8));
        SCHEDULES.put("plateau_abs", o -> new ReduceLROnPlateau(o, "min", 0.3, 0, 0.01, "abs", 1, 0.0, 0.04));
        SCHEDULES.put("plateau_max_rel", o -> new ReduceLROnPlateau(o, "max", 0.5, 3));
        SCHEDULES.put("sequential", o -> new SequentialLR(o, List.of(new LinearLR(o, 0.1, 1.0, 4),
                                                                     new CosineAnnealingLR(o, 10)), new int[] {4}));
        SCHEDULES.put("sequential_three", o -> new SequentialLR(o, List.of(new ConstantLR(o, 0.5, 2),
                                                                           new ExponentialLR(o, 0.8),
                                                                           new StepLR(o, 2, 0.1)), new int[] {3, 8}));
        SCHEDULES.put("sequential_restarts", o -> new SequentialLR(
            o, List.of(new PolynomialLR(o, 4, 1.0), new MultiStepLR(o, new int[] {2, 4}, 0.5),
                       new LambdaLR(o, epoch -> Math.pow(0.9, epoch)), new OneCycleLR(o, 1.0, 10)),
            new int[] {3, 8, 11}));
        SCHEDULES.put("chained", o -> new ChainedScheduler(List.of(new LinearLR(o, 0.2, 1.0, 5),
                                                                   new ExponentialLR(o, 0.9))));
        SCHEDULES.put("chained_in_sequential", o -> new SequentialLR(
            o, List.of(new ChainedScheduler(List.of(new ConstantLR(o, 0.5, 3), new StepLR(o, 2, 0.5))),
                       new ExponentialLR(o, 0.7)), new int[] {6}));
        SCHEDULES.put("train_sgd_cosine", o -> new CosineAnnealingLR(o, 12, 0.001));
        SCHEDULES.put("train_adam_onecycle", o -> new OneCycleLR(o, 0.3, 12));
        SCHEDULES.put("train_sgd_warmup", o -> new SequentialLR(o, List.of(new LinearLR(o, 0.2, 1.0, 3),
                                                                           new StepLR(o, 3, 0.5)), new int[] {3}));
        SCHEDULES.put("train_rmsprop_plateau", o -> new ReduceLROnPlateau(o, "min", 0.5, 0));
        TRAINED.put("train_sgd_cosine", p -> new SGD(p.both(), 0.1, 0.9));
        TRAINED.put("train_adam_onecycle", p -> new Adam(p.both(), 0.01));
        TRAINED.put("train_sgd_warmup", p -> {
            Optimizer optimizer = new SGD(List.of(p.w), 0.1, 0.8, 0.0, 0.0, true);
            optimizer.addParamGroup(List.of(p.b), Map.of("lr", 0.2));
            return optimizer;
        });
        TRAINED.put("train_rmsprop_plateau", p -> new RMSprop(p.both(), 0.3));
    }

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        assertEquals(Parity.cases("schedulers.json").keySet(), SCHEDULES.keySet());
    }

    /** An optimizer with two groups, rates 0.1 and 0.05, as in the recording. */
    private static Optimizer twoGroups(String kind) {
        List<Parameter> first = List.of(new Parameter(Tensor.zeros(3, 1)));
        Optimizer optimizer = kind.equals("sgd") ? new SGD(first, 0.1, 0.9) : new Adam(first, 0.1);
        optimizer.addParamGroup(List.of(new Parameter(Tensor.zeros(1))), Map.of("lr", 0.05));
        return optimizer;
    }

    private static double[] values() {
        List<Object> recorded = Expected.list(Parity.file("schedulers.json").get("values"));
        return recorded.stream().mapToDouble(Parity::number).toArray();
    }

    private static void step(LRScheduler schedule, double value) {
        if (schedule instanceof ReduceLROnPlateau plateau) {
            plateau.step(value);
        } else {
            schedule.step();
        }
    }

    private static double[] momentums(Optimizer optimizer) {
        return optimizer.paramGroups().stream()
            .mapToDouble(g -> g.has("beta1") ? g.get("beta1") : g.get("momentum")).toArray();
    }

    private static double[] rates(Optimizer optimizer) {
        return optimizer.paramGroups().stream().mapToDouble(ParamGroup::lr).toArray();
    }

    /** Within 1 part in a million million: Java's cos and pow may differ from Python's in the last digit. */
    private static void assertClose(Object expected, double[] actual, String what) {
        List<Object> numbers = Expected.list(expected);
        assertEquals(numbers.size(), actual.length, what);
        for (int i = 0; i < actual.length; i++) {
            double e = Parity.number(numbers.get(i));
            if (!(Math.abs(e - actual[i]) <= 1e-12 * Math.max(Math.abs(e), 1e-3))) {
                fail(what + ": group " + i + " has " + actual[i] + ", PyTorch gives " + e);
            }
        }
    }

    @TestFactory
    List<DynamicTest> everyScheduleGivesPyTorchsRates() {
        double[] values = values();
        List<DynamicTest> tests = new ArrayList<>();
        Parity.cases("schedulers.json").forEach((name, recorded) -> {
            if (TRAINED.containsKey(name)) {
                return;
            }
            tests.add(DynamicTest.dynamicTest(name, () -> {
                Optimizer optimizer = twoGroups((String) recorded.get("optimizer"));
                LRScheduler schedule = SCHEDULES.get(name).apply(optimizer);
                List<Object> lrs = Expected.list(recorded.get("lrs"));
                List<Object> last = Expected.list(recorded.get("last"));
                List<Object> momentum = Expected.list(recorded.get("momentum"));
                for (int epoch = 0; epoch < lrs.size(); epoch++) {
                    if (epoch > 0) {
                        step(schedule, values[epoch - 1]);
                    }
                    String what = name + " after " + epoch + " steps";
                    assertClose(lrs.get(epoch), rates(optimizer), what + ": the rate");
                    assertClose(last.get(epoch), schedule.getLastLr(), what + ": getLastLr()");
                    assertClose(momentum.get(epoch), momentums(optimizer), what + ": the momentum");
                }
                if (recorded.get("last_epoch") != null) {
                    assertEquals(Parity.number(recorded.get("last_epoch")), schedule.lastEpoch(), name + ": lastEpoch()");
                }
            }));
        });
        return tests;
    }

    @TestFactory
    List<DynamicTest> trainingWithAScheduleFollowsPyTorchStepByStep() {
        List<DynamicTest> tests = new ArrayList<>();
        TRAINED.forEach((name, make) -> tests.add(DynamicTest.dynamicTest(name, () -> {
            Map<String, Object> recorded = Parity.cases("schedulers.json").get(name);
            Parity.Problem problem = new Parity.Problem();
            Optimizer optimizer = make.apply(problem);
            LRScheduler schedule = SCHEDULES.get(name).apply(optimizer);
            List<Object> after = Expected.list(recorded.get("after"));
            List<Object> lrs = Expected.list(recorded.get("lrs"));
            for (int step = 0; step < problem.steps; step++) {
                optimizer.zeroGrad();
                Tensor loss = problem.loss();
                loss.backward();
                optimizer.step();
                step(schedule, loss.item());
                problem.assertWeights(after.get(step), name + " after step " + (step + 1));
                assertClose(lrs.get(step), rates(optimizer), name + " after step " + (step + 1) + ": the rate");
            }
        })));
        return tests;
    }

    /**
     * Stopping after 5 steps, saving the optimizer and the schedule, and going on in new ones gives exactly the
     * rates and momentums of an unbroken run. The order is PyTorch's: make both, load the optimizer, load the
     * schedule.
     */
    @TestFactory
    List<DynamicTest> aSavedScheduleGoesOnWhereItStopped() {
        double[] values = values();
        List<DynamicTest> tests = new ArrayList<>();
        Parity.cases("schedulers.json").forEach((name, recorded) -> {
            if (TRAINED.containsKey(name)) {
                return;
            }
            tests.add(DynamicTest.dynamicTest(name, () -> {
                String kind = (String) recorded.get("optimizer");
                Optimizer unbroken = twoGroups(kind);
                LRScheduler whole = SCHEDULES.get(name).apply(unbroken);
                Optimizer stopped = twoGroups(kind);
                LRScheduler first = SCHEDULES.get(name).apply(stopped);
                for (int epoch = 0; epoch < 5; epoch++) {
                    step(whole, values[epoch]);
                    step(first, values[epoch]);
                }
                Optimizer resumed = twoGroups(kind);
                LRScheduler second = SCHEDULES.get(name).apply(resumed);
                resumed.loadStateDict(stopped.stateDict());
                second.loadStateDict(first.stateDict());
                assertArrayEquals(whole.getLastLr(), second.getLastLr(), name + ": straight after loading");
                for (int epoch = 5; epoch < values.length; epoch++) {
                    step(whole, values[epoch]);
                    step(second, values[epoch]);
                    assertArrayEquals(rates(unbroken), rates(resumed), name + ": the rate after epoch " + (epoch + 1));
                    assertArrayEquals(momentums(unbroken), momentums(resumed), name + ": the momentum");
                    assertArrayEquals(whole.getLastLr(), second.getLastLr(), name + ": getLastLr()");
                    assertEquals(whole.lastEpoch(), second.lastEpoch());
                }
            }));
        });
        return tests;
    }

    @Test
    void settingsThatMakeNoSenseAreRefused() {
        Optimizer o = twoGroups("sgd");
        Class<IllegalArgumentException> refused = IllegalArgumentException.class;
        assertThrows(refused, () -> new MultiStepLR(o, new int[] {2}, -1.0));
        assertThrows(refused, () -> new ConstantLR(o, 0.0, 3));
        assertThrows(refused, () -> new ConstantLR(o, 1.5, 3));
        assertThrows(refused, () -> new LinearLR(o, 0.0, 1.0, 3));
        assertThrows(refused, () -> new LinearLR(o, 0.5, 1.5, 3));
        assertThrows(refused, () -> new LinearLR(o, 0.5, 1.0, 0));
        assertThrows(refused, () -> new ExponentialLR(o, -0.5));
        assertThrows(refused, () -> new ExponentialLR(null, 0.5));
        assertThrows(refused, () -> new CosineAnnealingLR(o, 0));
        assertThrows(refused, () -> new CosineAnnealingWarmRestarts(o, 0));
        assertThrows(refused, () -> new CosineAnnealingWarmRestarts(o, 3, 0, 0.0));
        assertThrows(refused, () -> new LambdaLR(o, List.of(epoch -> 1.0)));
        assertThrows(refused, () -> new LambdaLR(null, epoch -> 1.0));
        assertThrows(refused, () -> new MultiplicativeLR(o, null));
        assertThrows(refused, () -> new PolynomialLR(o, 0, 1.0));
        assertThrows(refused, () -> new OneCycleLR(o, 1.0, 0));
        assertThrows(refused, () -> new OneCycleLR(o, new double[] {1.0}, 10, 1.5, "cos", true, 0.85, 0.95, 25, 1e4, false));
        assertThrows(refused, () -> new OneCycleLR(o, new double[] {1.0}, 10, 0.3, "sin", true, 0.85, 0.95, 25, 1e4, false));
        assertThrows(refused, () -> new OneCycleLR(o, new double[3], 10, 0.3, "cos", true, 0.85, 0.95, 25, 1e4, false));
        Optimizer noMomentum = new Adagrad(List.of(new Parameter(Tensor.zeros(1))), 0.1);
        assertThrows(refused, () -> new OneCycleLR(noMomentum, 1.0, 10), "PyTorch refuses it too");
        assertThrows(refused, () -> new ReduceLROnPlateau(o, "min", 1.0, 3));
        assertThrows(refused, () -> new ReduceLROnPlateau(o, "best", 0.1, 3));
        assertThrows(refused, () -> new ReduceLROnPlateau(o, "min", 0.1, 3, 1e-4, "both", 0, 0.0, 1e-8));
        assertThrows(refused, () -> new SequentialLR(o, List.of(), new int[0]));
        assertThrows(refused, () -> new ChainedScheduler(List.of()));
        LRScheduler plateau = new ReduceLROnPlateau(o);
        assertThrows(refused, () -> new ChainedScheduler(List.of(plateau)));
        assertThrows(UnsupportedOperationException.class, plateau::step);
        LRScheduler other = new StepLR(twoGroups("sgd"), 2);
        LRScheduler mine = new StepLR(o, 2);
        assertThrows(refused, () -> new SequentialLR(o, List.of(mine, other), new int[] {3}));
        assertThrows(refused, () -> new SequentialLR(o, List.of(mine, mine), new int[] {3, 4}));
    }

    /** PyTorch 2.15 raises ValueError on the step after total_steps; here: IllegalStateException. */
    @Test
    void aCycleCannotBeSteppedPastItsEnd() {
        LRScheduler cycle = new OneCycleLR(twoGroups("sgd"), 1.0, 3);
        cycle.step();
        cycle.step();
        cycle.step();
        assertThrows(IllegalStateException.class, cycle::step);
    }

    @Test
    void aGroupAddedLaterAndAWrongStateAreRefused() {
        Optimizer o = twoGroups("sgd");
        LRScheduler schedule = new StepLR(o, 1, 0.5);
        Map<String, Object> saved = schedule.stateDict();
        assertEquals(List.of(0.1, 0.05), saved.get("base_lrs"));
        assertEquals(0L, saved.get("last_epoch"));
        assertEquals(0.1, o.paramGroups().get(0).get("initial_lr"), "PyTorch keeps the starting rate in the group");
        LRScheduler oneGroup = new StepLR(new SGD(List.of(new Parameter(Tensor.zeros(1))), 0.1), 1);
        assertThrows(IllegalArgumentException.class, () -> oneGroup.loadStateDict(saved));
        assertThrows(IllegalArgumentException.class, () -> schedule.loadStateDict(Map.of("last_epoch", 3L)));
        LRScheduler two = new ChainedScheduler(List.of(new StepLR(o, 2), new StepLR(o, 3)));
        LRScheduler one = new ChainedScheduler(List.of(new StepLR(o, 2)));
        assertThrows(IllegalArgumentException.class, () -> one.loadStateDict(two.stateDict()));
        LRScheduler nested = new SequentialLR(o, List.of(new StepLR(o, 2), new ChainedScheduler(List.of(new StepLR(o, 3))),
                                                         new SequentialLR(o, List.of(new StepLR(o, 2)), new int[0])),
                                              new int[] {1, 2});
        assertThrows(UnsupportedOperationException.class, nested::step, "a combined schedule cannot start late");
        o.addParamGroup(List.of(new Parameter(Tensor.zeros(1))));
        assertThrows(IllegalStateException.class, schedule::step);
    }

    /** An optimizer written against the first version of the class still works: its own step, lr and parameters. */
    @Test
    void anOptimizerWrittenTheOldWayStillWorks() {
        Parameter w = new Parameter(new float[] {1f, 2f}, 2);
        Optimizer sign = new Optimizer(List.of(w), 0.5) {
            @Override
            public void step() {
                for (Parameter parameter : parameters) {
                    float[] g = parameter.grad().data();
                    for (int i = 0; i < g.length; i++) {
                        parameter.data()[i] -= (float) (lr * Math.signum(g[i]));
                    }
                }
            }
        };
        LRScheduler schedule = new StepLR(sign, 1, 0.5);
        w.sum().backward();
        sign.step();
        assertArrayEquals(new float[] {0.5f, 1.5f}, w.data());
        schedule.step();
        sign.step();
        assertArrayEquals(new float[] {0.25f, 1.25f}, w.data(), "the field lr follows the schedule");
    }
}
