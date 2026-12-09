package minitorch.nn;

import minitorch.Tensor;

/**
 * The gated recurrent unit layer (PyTorch: {@code torch.nn.GRU}). At each step, with the input's part a = x W_ih^T +
 * b_ih and the state's part b = h W_hh^T + b_hh, each cut in three in PyTorch's order (reset r, update z, new n):
 * r = sigmoid(a_r + b_r), z = sigmoid(a_z + b_z), n = tanh(a_n + r * b_n), then h = (1 - z) * n + z * h. Inputs
 * are (length, batch, input), or (batch, length, input) with {@code batchFirst}, or (length, input).
 */
public class GRU extends Recurrent {
    public GRU(int inputSize, int hiddenSize) {
        this(inputSize, hiddenSize, 1, true, false, 0.0, false);
    }

    /** In PyTorch's order; dropout goes between layers, in training. */
    public GRU(int inputSize, int hiddenSize, int numLayers, boolean bias, boolean batchFirst, double dropout,
               boolean bidirectional) {
        super(3, inputSize, hiddenSize, numLayers, bias, batchFirst, dropout, bidirectional);
    }

    /** From the starting hidden state h0 (zeros when null): (layers * directions, batch, hidden). */
    public RnnOutput forward(Tensor input, Tensor h0) {
        return run(input, h0, null);
    }

    @Override
    void step(Tensor input, Tensor[] state, Parameter weightHh, Parameter biasHh) {
        Tensor own = Functional.linear(state[0], weightHh, biasHh);
        Tensor reset = gate(input, 0).add(gate(own, 0)).sigmoid();
        Tensor update = gate(input, 1).add(gate(own, 1)).sigmoid();
        Tensor fresh = gate(input, 2).add(reset.mul(gate(own, 2))).tanh();
        state[0] = fresh.add(update.mul(state[0].sub(fresh)));
    }
}
