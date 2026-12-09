package minitorch.nn;

import minitorch.Tensor;

/**
 * The plain recurrent layer (PyTorch: {@code torch.nn.RNN}): at each step h = tanh(x W_ih^T + b_ih + h W_hh^T +
 * b_hh), or relu instead of tanh. Inputs are (length, batch, input), or (batch, length, input) with
 * {@code batchFirst}, or (length, input). {@link #forward(Tensor, Tensor)} also gives the last hidden state.
 */
public class RNN extends Recurrent {
    private final boolean relu;

    public RNN(int inputSize, int hiddenSize) {
        this(inputSize, hiddenSize, 1, "tanh", true, false, 0.0, false);
    }

    /** In PyTorch's order. {@code nonlinearity}: "tanh" or "relu"; dropout goes between layers, in training. */
    public RNN(int inputSize, int hiddenSize, int numLayers, String nonlinearity, boolean bias, boolean batchFirst,
               double dropout, boolean bidirectional) {
        super(1, inputSize, hiddenSize, numLayers, bias, batchFirst, dropout, bidirectional);
        if (!nonlinearity.equals("tanh") && !nonlinearity.equals("relu")) {
            throw new IllegalArgumentException("the nonlinearity is \"tanh\" or \"relu\"; got \"" + nonlinearity
                                               + "\"");
        }
        relu = nonlinearity.equals("relu");
    }

    /** From the starting hidden state h0 (zeros when null): (layers * directions, batch, hidden). */
    public RnnOutput forward(Tensor input, Tensor h0) {
        return run(input, h0, null);
    }

    @Override
    void step(Tensor input, Tensor[] state, Parameter weightHh, Parameter biasHh) {
        Tensor sum = input.add(Functional.linear(state[0], weightHh, biasHh));
        state[0] = relu ? sum.relu() : sum.tanh();
    }
}
