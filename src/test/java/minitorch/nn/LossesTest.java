package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;

import minitorch.Expected;
import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/** The losses and their options against PyTorch (losses.json) and against finite differences. */
class LossesTest {
    private static final Cases CASES = new Cases("losses.json");

    private static int[] ints(Map<String, Object> recorded) {
        return Expected.ints(recorded.get("ints"));
    }

    /** A cross-entropy case: class numbers from the file, and the class weights as the second tensor when given. */
    private static void crossEntropy(String name, boolean weighted, int ignoreIndex, Reduction reduction,
                                     double smoothing) {
        CASES.add(name, recorded -> new Cases.Setup(null, in -> new CrossEntropyLoss(
            weighted ? in.get(1) : null, ignoreIndex, reduction, smoothing).forward(in.get(0), ints(recorded))));
    }

    private static void nll(String name, boolean weighted, Reduction reduction) {
        CASES.add(name, recorded -> new Cases.Setup(null, in -> new NLLLoss(
            weighted ? in.get(1) : null, -100, reduction).forward(in.get(0), ints(recorded))));
    }

    static {
        Map<String, Reduction> reductions = Map.of("mean", Reduction.MEAN, "sum", Reduction.SUM, "none",
                                                   Reduction.NONE);
        reductions.forEach((name, reduction) -> {
            CASES.function("mse_" + name, in -> new MSELoss(reduction).forward(in.get(0), in.get(1)));
            CASES.function("l1_" + name, in -> new L1Loss(reduction).forward(in.get(0), in.get(1)));
            CASES.function("smooth_l1_" + name, in -> new SmoothL1Loss(reduction, 1.0).forward(in.get(0), in.get(1)));
            CASES.function("huber_" + name, in -> new HuberLoss(reduction, 1.0).forward(in.get(0), in.get(1)));
        });
        CASES.function("smooth_l1_beta", in -> Functional.smoothL1Loss(in.get(0), in.get(1), 0.5, Reduction.MEAN));
        CASES.function("smooth_l1_beta_0", in -> Functional.smoothL1Loss(in.get(0), in.get(1), 0.0, Reduction.MEAN));
        CASES.function("huber_delta", in -> Functional.huberLoss(in.get(0), in.get(1), 2.0, Reduction.MEAN));

        crossEntropy("ce_sum", false, -100, Reduction.SUM, 0.0);
        crossEntropy("ce_none", false, -100, Reduction.NONE, 0.0);
        crossEntropy("ce_none_ignore", false, -100, Reduction.NONE, 0.0);
        crossEntropy("ce_weight", true, -100, Reduction.MEAN, 0.0);
        crossEntropy("ce_weight_ignore", true, -100, Reduction.MEAN, 0.0);
        crossEntropy("ce_weight_sum", true, -100, Reduction.SUM, 0.0);
        crossEntropy("ce_weight_none", true, -100, Reduction.NONE, 0.0);
        crossEntropy("ce_smooth", false, -100, Reduction.MEAN, 0.1);
        crossEntropy("ce_smooth_ignore", false, -100, Reduction.MEAN, 0.2);
        crossEntropy("ce_smooth_sum", false, -100, Reduction.SUM, 0.1);
        crossEntropy("ce_smooth_none_ignore", false, -100, Reduction.NONE, 0.1);
        crossEntropy("ce_smooth_weight", true, -100, Reduction.MEAN, 0.1);
        crossEntropy("ce_smooth_weight_ignore_2", true, 2, Reduction.MEAN, 0.3);
        crossEntropy("ce_smooth_weight_sum", true, -100, Reduction.SUM, 0.1);
        crossEntropy("ce_smooth_weight_none_ignore", true, -100, Reduction.NONE, 0.1);
        crossEntropy("ce_smooth_1", false, -100, Reduction.MEAN, 1.0);
        CASES.function("ce_probabilities", in -> new CrossEntropyLoss().forward(in.get(0), in.get(1)));
        CASES.function("ce_probabilities_weight_smooth_sum", in ->
            new CrossEntropyLoss(in.get(2), -100, Reduction.SUM, 0.2).forward(in.get(0), in.get(1)));
        CASES.function("ce_probabilities_none", in ->
            Functional.crossEntropy(in.get(0), in.get(1), null, Reduction.NONE, 0.0));
        CASES.add("nll", recorded -> new Cases.Setup(null, in -> new NLLLoss().forward(in.get(0), ints(recorded))));
        CASES.add("nll_ignore", recorded -> new Cases.Setup(null, in ->
            Functional.nllLoss(in.get(0), ints(recorded))));
        nll("nll_weight", true, Reduction.MEAN);
        nll("nll_weight_ignore_sum", true, Reduction.SUM);
        nll("nll_weight_none", true, Reduction.NONE);

        crossEntropy("ce_places", false, -100, Reduction.MEAN, 0.0);
        crossEntropy("ce_places_weight_smooth_none", true, -100, Reduction.NONE, 0.1);
        CASES.add("nll_places_sum", recorded -> new Cases.Setup(null, in ->
            new NLLLoss(null, -100, Reduction.SUM).forward(in.get(0), ints(recorded))));
        CASES.function("ce_places_probabilities", in -> new CrossEntropyLoss().forward(in.get(0), in.get(1)));
        CASES.add("ce_places_plain", recorded -> new Cases.Setup(null, in ->
            Functional.crossEntropy(in.get(0), ints(recorded))));
        CASES.function("bce", in -> new BCELoss().forward(in.get(0), in.get(1)));
        CASES.function("bce_soft_target_sum", in -> new BCELoss(null, Reduction.SUM).forward(in.get(0), in.get(1)));
        CASES.function("bce_weight_none", in -> new BCELoss(in.get(2), Reduction.NONE).forward(in.get(0), in.get(1)));
        CASES.function("bce_class_weight", in -> new BCELoss(in.get(2), Reduction.MEAN).forward(in.get(0), in.get(1)));
        CASES.function("bce_ends", in ->
            Functional.binaryCrossEntropy(in.get(0), in.get(1), null, Reduction.NONE));
        CASES.function("bce_logits", in -> new BCEWithLogitsLoss().forward(in.get(0), in.get(1)));
        CASES.function("bce_logits_soft_sum", in ->
            new BCEWithLogitsLoss(null, Reduction.SUM, null).forward(in.get(0), in.get(1)));
        CASES.function("bce_logits_pos_weight", in ->
            new BCEWithLogitsLoss(null, Reduction.MEAN, in.get(2)).forward(in.get(0), in.get(1)));
        CASES.function("bce_logits_weight_pos_weight_none", in ->
            new BCEWithLogitsLoss(in.get(2), Reduction.NONE, in.get(3)).forward(in.get(0), in.get(1)));
        CASES.function("bce_logits_far", in ->
            new BCEWithLogitsLoss(null, Reduction.NONE, in.get(2)).forward(in.get(0), in.get(1)));

        CASES.function("kl_mean", in -> new KLDivLoss().forward(in.get(0), in.get(1)));
        CASES.function("kl_sum", in -> new KLDivLoss(Reduction.SUM, false).forward(in.get(0), in.get(1)));
        CASES.function("kl_none", in -> new KLDivLoss(Reduction.NONE, false).forward(in.get(0), in.get(1)));
        CASES.function("kl_batchmean", in -> new KLDivLoss(Reduction.BATCH_MEAN, false).forward(in.get(0), in.get(1)));
        CASES.function("kl_log_target_batchmean", in ->
            new KLDivLoss(Reduction.BATCH_MEAN, true).forward(in.get(0), in.get(1)));

        CASES.function("cosine_embedding", in ->
            new CosineEmbeddingLoss().forward(in.get(0), in.get(1), in.get(2)));
        CASES.function("cosine_embedding_margin_sum", in ->
            new CosineEmbeddingLoss(-0.3, Reduction.SUM).forward(in.get(0), in.get(1), in.get(2)));
        CASES.function("cosine_embedding_none", in ->
            new CosineEmbeddingLoss(0.2, Reduction.NONE).forward(in.get(0), in.get(1), in.get(2)));
        CASES.function("margin_ranking", in -> new MarginRankingLoss().forward(in.get(0), in.get(1), in.get(2)));
        CASES.function("margin_ranking_margin_sum", in ->
            new MarginRankingLoss(0.7, Reduction.SUM).forward(in.get(0), in.get(1), in.get(2)));
        CASES.function("margin_ranking_none", in ->
            new MarginRankingLoss(0.4, Reduction.NONE).forward(in.get(0), in.get(1), in.get(2)));
        // probabilities at the very ends and scores far out: the slopes there are huge or 0, and a step of 0.01
        // would leave the allowed range
        CASES.withoutDifferences("bce_ends", "bce_logits_far");
    }

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        CASES.assertComplete();
    }

    @TestFactory
    List<DynamicTest> everyLossGivesWhatPyTorchGives() {
        return CASES.tests();
    }

    @Test
    void theDefaultsArePyTorchs() {
        Tensor a = Torch.tensor(0.5f, -1f, 2f);
        Tensor b = Torch.tensor(0f, 1f, 0.5f);
        assertEquals(Functional.l1Loss(a, b, Reduction.MEAN).item(), Functional.l1Loss(a, b).item());
        assertEquals(Functional.l1Loss(a, b).item(), new L1Loss().forward(a, b).item());
        assertEquals(Functional.smoothL1Loss(a, b, 1.0, Reduction.MEAN).item(), Functional.smoothL1Loss(a, b).item());
        assertEquals(Functional.smoothL1Loss(a, b).item(), new SmoothL1Loss().forward(a, b).item());
        assertEquals(Functional.huberLoss(a, b, 1.0, Reduction.MEAN).item(), Functional.huberLoss(a, b).item());
        assertEquals(Functional.huberLoss(a, b).item(), new HuberLoss().forward(a, b).item());
        Tensor p = Torch.tensor(0.2f, 0.7f, 0.9f);
        Tensor t = Torch.tensor(0f, 1f, 1f);
        assertEquals(Functional.binaryCrossEntropy(p, t, null, Reduction.MEAN).item(),
                     Functional.binaryCrossEntropy(p, t).item());
        assertEquals(Functional.binaryCrossEntropyWithLogits(a, t, null, null, Reduction.MEAN).item(),
                     Functional.binaryCrossEntropyWithLogits(a, t).item());
        Tensor logs = p.log();
        assertEquals(Functional.klDiv(logs, p, Reduction.MEAN, false).item(), Functional.klDiv(logs, p).item());
        assertEquals(Shape.of(3), Functional.mseLoss(a, b, Reduction.NONE).shape());
    }

    @Test
    void theMeanOverNoRowIsNotANumberAsInPyTorch() {
        Tensor scores = Torch.randn(2, 3);
        int[] none = {-100, -100};
        assertTrue(Float.isNaN(Functional.nllLoss(scores, none).item()));
        assertTrue(Float.isNaN(Functional.crossEntropy(scores, none, null, -100, Reduction.MEAN, 0.1).item()));
        assertEquals(0f, Functional.crossEntropy(scores, none, null, -100, Reduction.SUM, 0.1).item());
    }

    @Test
    void whatDoesNotFitIsRefused() {
        Tensor a = Torch.zeros(2, 3);
        Tensor b = Torch.zeros(3);
        Tensor half = Torch.full(new int[] {2, 3}, 0.5);
        int[] two = {0, 1};
        Reduction reduction = Reduction.MEAN;
        Tensor big = Torch.zeros(4, 2, 3);
        Tensor table = Torch.zeros(1, 3);
        Tensor short2 = Torch.zeros(2);
        int[] oneTarget = new int[1];
        int[] tooHigh = {0, 3};
        assertThrows(IllegalArgumentException.class, () -> Functional.mseLoss(a, b, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.l1Loss(a, b, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.smoothL1Loss(a, b, 1.0, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.huberLoss(a, b, 1.0, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.smoothL1Loss(a, a, -1.0, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.huberLoss(a, a, 0.0, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.binaryCrossEntropy(half, b, null, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.klDiv(a, b, reduction, false));
        assertThrows(IllegalArgumentException.class, () ->
            Functional.binaryCrossEntropyWithLogits(a, b, null, null, reduction));
        assertThrows(IllegalArgumentException.class, () ->
            Functional.binaryCrossEntropyWithLogits(a, a, null, big, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.cosineEmbeddingLoss(a, a, b, 0.0, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.cosineEmbeddingLoss(a, b, b, 0.0, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.marginRankingLoss(b, b, a, 0.0, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.marginRankingLoss(a, b, a, 0.0, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.nllLoss(a, oneTarget, null, -100, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.nllLoss(a, two, table, -100, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.nllLoss(a, two, short2, -100, reduction));
        assertThrows(IndexOutOfBoundsException.class, () -> Functional.nllLoss(a, tooHigh, null, -100, reduction));
        assertThrows(IllegalArgumentException.class, () -> Functional.crossEntropy(a, two, null, -100, reduction, 1.5));
        assertThrows(IllegalArgumentException.class, () -> Functional.crossEntropy(a, b, null, reduction, 0.0));
        assertThrows(IllegalArgumentException.class, () -> Functional.crossEntropy(b, b, null, reduction, 0.0));
        assertThrows(IllegalArgumentException.class, () -> Functional.crossEntropy(a, a, null, reduction, -0.1));
        Tensor outside = Torch.tensor(0.5f, 1.5f);
        assertThrows(IllegalArgumentException.class, () -> Functional.binaryCrossEntropy(outside, outside));
        // BATCH_MEAN belongs to klDiv alone
        assertThrows(IllegalArgumentException.class, () -> Functional.mseLoss(a, a, Reduction.BATCH_MEAN));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.nllLoss(a, two, null, -100, Reduction.BATCH_MEAN));
        Tensor one = Tensor.scalar(0.5f);
        assertThrows(IllegalArgumentException.class, () -> Functional.klDiv(one, one, Reduction.BATCH_MEAN, false));
    }
}
