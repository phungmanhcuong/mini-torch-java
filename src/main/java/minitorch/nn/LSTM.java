package minitorch.nn;

import minitorch.Tensor;

/**
 * The long short-term memory layer (PyTorch: {@code torch.nn.LSTM}). At each step, from the gates
 * x W_ih^T + b_ih + h W_hh^T + b_hh, cut in four in PyTorch's order (input i, forget f, cell g, output o):
 * c = sigmoid(f) * c + sigmoid(i) * tanh(g), then h = sigmoid(o) * tanh(c). Inputs are (length, batch, input), or
 * (batch, length, input) with {@code batchFirst}, or (length, input). Not here: {@code proj_size}.
 */
public class LSTM extends Recurrent {
    public LSTM(int inputSize, int hiddenSize) {
        this(inputSize, hiddenSize, 1, true, false, 0.0, false);
    }

    /** In PyTorch's order; dropout goes between layers, in training. */
    public LSTM(int inputSize, int hiddenSize, int numLayers, boolean bias, boolean batchFirst, double dropout,
                boolean bidirectional) {
        super(4, inputSize, hiddenSize, numLayers, bias, batchFirst, dropout, bidirectional);
    }

    /** From the starting hidden and cell states (zeros when null): (layers * directions, batch, hidden). */
    public RnnOutput forward(Tensor input, Tensor h0, Tensor c0) {
        return run(input, h0, c0);
    }

    @Override
    boolean hasCell() {
        return true;
    }

    @Override
    void step(Tensor input, Tensor[] state, Parameter weightHh, Parameter biasHh) {
        Tensor gates = input.add(Functional.linear(state[0], weightHh, biasHh));
        Tensor cell = gate(gates, 1).sigmoid().mul(state[1]).add(gate(gates, 0).sigmoid().mul(gate(gates, 2).tanh()));
        state[0] = gate(gates, 3).sigmoid().mul(cell.tanh());
        state[1] = cell;
    }
}
