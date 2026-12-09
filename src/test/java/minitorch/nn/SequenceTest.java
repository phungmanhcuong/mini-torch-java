package minitorch.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;

import minitorch.Shape;
import minitorch.Tensor;
import minitorch.Torch;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

/** Attention, the Transformer encoder layer and the recurrent layers, against PyTorch (sequence.json). */
class SequenceTest {
    private static final double NAN = Double.NaN;

    /** The tensors flattened and joined, as the recorder joins several results into one. */
    private static Tensor flat(Tensor... parts) {
        List<Tensor> flattened = new ArrayList<>();
        for (Tensor part : parts) {
            flattened.add(part.reshape(-1));
        }
        return Torch.cat(flattened, 0);
    }

    private static Tensor rnn(RnnOutput out) {
        return out.cell() == null ? flat(out.output(), out.hidden()) : flat(out.output(), out.hidden(), out.cell());
    }

    private static Tensor flat(MultiheadAttention.Output out) {
        return flat(out.output(), out.weights());
    }

    private static final Cases CASES = new Cases("sequence.json")
        .function("sdpa", in -> Functional.scaledDotProductAttention(in.get(0), in.get(1), in.get(2), false))
        .function("sdpa_causal", in -> Functional.scaledDotProductAttention(in.get(0), in.get(1), in.get(2), true))
        .function("sdpa_causal_fewer_queries",
                  in -> Functional.scaledDotProductAttention(in.get(0), in.get(1), in.get(2), true))
        .function("sdpa_causal_more_queries",
                  in -> Functional.scaledDotProductAttention(in.get(0), in.get(1), in.get(2), true))
        .function("sdpa_mask_scale", in -> Functional.scaledDotProductAttention(in.get(0), in.get(1), in.get(2),
                                                                                in.get(3), 0.0, false, 0.3))
        .function("sdpa_broadcast", in -> Functional.scaledDotProductAttention(in.get(0), in.get(1), in.get(2), false))
        .layer("mha_self", () -> new MultiheadAttention(8, 2),
               m -> in -> flat(m.forward(in.get(0), in.get(0), in.get(0), null, null, false, true, true)))
        .layer("mha_cross_masks_heads", () -> new MultiheadAttention(8, 4, 0.0, true, true),
               m -> in -> flat(m.forward(in.get(0), in.get(1), in.get(2), in.get(3), in.get(4), false, true, false)))
        .layer("mha_single_causal", () -> new MultiheadAttention(6, 3),
               m -> in -> flat(m.forward(in.get(0), in.get(0), in.get(0), null, null, true, true, true)))
        .layer("mha_no_bias", () -> new MultiheadAttention(6, 2, 0.0, false, true))
        .layer("encoder_layer", () -> new TransformerEncoderLayer(8, 2, 16, 0.0, "relu", 1e-5, false, false, true))
        .layer("encoder_layer_gelu_norm_first_padding",
               () -> new TransformerEncoderLayer(8, 2, 16, 0.0, "gelu", 1e-5, true, true, true),
               m -> in -> m.forward(in.get(0), null, in.get(1), false))
        .layer("encoder_layer_causal_no_bias",
               () -> new TransformerEncoderLayer(8, 2, 16, 0.0, "relu", 1e-5, false, false, false),
               m -> in -> m.forward(in.get(0), null, null, true))
        .layer("rnn_tanh_h0", () -> new RNN(3, 4), m -> in -> rnn(m.forward(in.get(0), in.get(1))))
        .layer("rnn_relu_two_layers_both_ways", () -> new RNN(3, 4, 2, "relu", true, true, 0.0, true),
               m -> in -> rnn(m.forward(in.get(0), null)))
        .layer("lstm_h0_c0", () -> new LSTM(3, 4), m -> in -> rnn(m.forward(in.get(0), in.get(1), in.get(2))))
        .layer("lstm_two_layers_both_ways", () -> new LSTM(3, 4, 2, true, true, 0.0, true),
               m -> in -> rnn(m.forward(in.get(0), null, null)))
        .layer("lstm_single", () -> new LSTM(3, 5), m -> in -> rnn(m.forward(in.get(0), null, null)))
        .layer("gru_h0", () -> new GRU(3, 4), m -> in -> rnn(m.forward(in.get(0), in.get(1))))
        .layer("gru_two_layers_both_ways_no_bias", () -> new GRU(3, 4, 2, false, false, 0.0, true),
               m -> in -> rnn(m.forward(in.get(0), null)))
        // ReLU corners lie within the step of the differences here; the GELU and tanh cases check the same paths
        .withoutDifferences("encoder_layer", "encoder_layer_causal_no_bias", "rnn_relu_two_layers_both_ways");

    @Test
    void theFileAndTheTestHoldTheSameCases() {
        CASES.assertComplete();
    }

    @TestFactory
    List<DynamicTest> everySequenceLayerGivesWhatPyTorchGives() {
        return CASES.tests();
    }

    @Test
    void shapesNamesAndDefaultsAreAsInPyTorch() {
        assertEquals(List.of("in_proj_weight", "in_proj_bias", "out_proj.weight", "out_proj.bias"),
                     List.copyOf(new MultiheadAttention(4, 2).stateDict().keySet()));
        assertTrue(new MultiheadAttention(4, 2).outProj().bias().data()[0] == 0f);
        assertNull(new MultiheadAttention(4, 2, 0.0, false, false).inProjBias());
        assertEquals(List.of("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0", "weight_ih_l0_reverse",
                             "weight_hh_l0_reverse", "bias_ih_l0_reverse", "bias_hh_l0_reverse"),
                     List.copyOf(new GRU(3, 4, 1, true, false, 0.0, true).stateDict().keySet()));
        assertEquals(Shape.of(16, 3), new LSTM(3, 4).namedParameters().get(0).getValue().shape());
        assertEquals(4, new RNN(3, 4).hiddenSize());
        Tensor x = Torch.randn(5, 2, 3);
        assertEquals(Shape.of(5, 2, 4), new RNN(3, 4).forward(x).shape());
        assertEquals(Shape.of(5, 2, 8), new LSTM(3, 4, 1, true, false, 0.0, true).forward(x).shape());
        RnnOutput gru = new GRU(3, 4).forward(x, null);
        assertNull(gru.cell());
        assertEquals(Shape.of(1, 2, 4), gru.hidden().shape());
        assertEquals(Shape.of(5, 2, 8), new TransformerEncoderLayer(8, 2).forward(Torch.randn(5, 2, 8)).shape());
        assertEquals(Shape.of(5, 8), new MultiheadAttention(8, 2).forward(Torch.randn(5, 8)).shape());
        assertEquals(Shape.of(3, 5, 8), new MultiheadAttention(8, 2).forward(Torch.randn(3, 5, 8), Torch.randn(4, 5, 8),
                                                                          Torch.randn(4, 5, 8)).shape());
        assertNull(new MultiheadAttention(8, 2).forward(Torch.randn(5, 8), Torch.randn(5, 8), Torch.randn(5, 8), null,
                                                       null, false, false, true).weights());
        assertNull(new LayerNorm(new int[] {4}, 1e-5, false, true).weight());
        assertEquals(Shape.of(2, 4), new LayerNorm(new int[] {4}, 1e-5, false, false).forward(Torch.randn(2, 4))
            .shape());
    }

    @Test
    void dropoutInTrainingOnlyAndCausalAttentionLooksBackOnly() {
        Tensor x = Torch.randn(4, 2, 8);
        TransformerEncoderLayer layer = new TransformerEncoderLayer(8, 2, 16, 0.5, "relu", 1e-5, false, false, true);
        layer.eval();
        assertEquals(layer.forward(x).data()[0], layer.forward(x).data()[0]);
        LSTM lstm = new LSTM(3, 4, 2, true, false, 0.5, false);
        lstm.eval();
        Tensor seq = Torch.randn(5, 1, 3);
        assertEquals(lstm.forward(seq).data()[3], lstm.forward(seq).data()[3]);
        // the first output of causal attention depends on the first key and value only
        Tensor q = Torch.randn(1, 3, 4);
        Tensor k = Torch.randn(1, 3, 4);
        Tensor v = Torch.randn(1, 3, 4);
        Tensor first = Functional.scaledDotProductAttention(q, k, v, true);
        assertEquals(v.data()[0], first.data()[0], 1e-6);
        Tensor dropped = Functional.scaledDotProductAttention(q, k, v, null, 1.0, false, NAN);
        assertEquals(0f, dropped.data()[0]);
    }

    @Test
    void badInputsAreRefused() {
        Tensor q = Torch.randn(2, 3, 4);
        assertThrows(IllegalArgumentException.class, () -> Functional.scaledDotProductAttention(q, Torch.randn(2, 3, 5),
                                                                                             q, false));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.scaledDotProductAttention(q, q, q, Torch.zeros(3, 3), 0.0, true, NAN));
        assertThrows(IllegalArgumentException.class,
                     () -> Functional.scaledDotProductAttention(q, q, q, null, 1.5, false, NAN));
        assertThrows(IllegalArgumentException.class, () -> Functional.scaledDotProductAttention(Torch.randn(4), q, q,
                                                                                             false));
        assertThrows(IllegalArgumentException.class, () -> new MultiheadAttention(6, 4));
        assertThrows(IllegalArgumentException.class, () -> new MultiheadAttention(6, 2, 1.5, true, false));
        MultiheadAttention mha = new MultiheadAttention(4, 2);
        assertThrows(IllegalArgumentException.class, () -> mha.forward(Torch.randn(3, 2, 5)));
        assertThrows(IllegalArgumentException.class,
                     () -> mha.forward(Torch.randn(3, 2, 4), Torch.randn(5, 3, 4), Torch.randn(5, 3, 4)));
        Tensor x = Torch.randn(3, 2, 4);
        assertThrows(IllegalArgumentException.class,
                     () -> mha.forward(x, x, x, Torch.zeros(2, 4), null, false, false, true));
        assertThrows(IllegalArgumentException.class,
                     () -> mha.forward(x, x, x, null, Torch.zeros(2, 3), false, false, true));
        assertEquals(Shape.of(3, 2, 4), mha.forward(x, x, x, null, Torch.zeros(4, 3, 3), false, false, true)
            .output().shape());
        assertThrows(IllegalArgumentException.class,
                     () -> new TransformerEncoderLayer(8, 2, 16, 0.1, "tanh", 1e-5, false, false, true));
        assertThrows(IllegalArgumentException.class, () -> new RNN(3, 4, 1, "sigmoid", true, false, 0.0, false));
        assertThrows(IllegalArgumentException.class, () -> new LSTM(0, 4));
        assertThrows(IllegalArgumentException.class, () -> new GRU(3, 4, 1, true, false, 2.0, false));
        assertThrows(IllegalArgumentException.class, () -> new RNN(3, 4).forward(Torch.randn(5, 2, 2)));
        assertThrows(IllegalArgumentException.class, () -> new RNN(3, 4).forward(Torch.randn(5, 2, 3),
                                                                                  Torch.zeros(2, 2, 4)));
        assertEquals(Shape.of(1, 4), new GRU(3, 4).forward(Torch.randn(5, 3), Torch.zeros(1, 4)).hidden().shape());
    }
}
