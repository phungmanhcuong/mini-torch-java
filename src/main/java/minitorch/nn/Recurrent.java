package minitorch.nn;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import minitorch.Tensor;
import minitorch.Torch;

/**
 * What RNN, LSTM and GRU share: the weights with PyTorch's names and shapes ({@code weight_ih_l0},
 * {@code weight_hh_l0}, {@code bias_ih_l0}, {@code bias_hh_l0}, and {@code _reverse} for the backward direction),
 * their starting numbers (evenly between -1/sqrt(hidden) and 1/sqrt(hidden)), the layers, the two directions, and
 * dropout between layers. Each step is worked out with tensor operations, so the gradients flow back through time.
 */
abstract class Recurrent extends Module {
    private final int inputSize;
    private final int hiddenSize;
    private final int numLayers;
    private final boolean batchFirst;
    private final double dropout;
    private final int directions;
    /** Per layer and direction: weight_ih, weight_hh, bias_ih, bias_hh (the biases may be null). */
    private final List<Parameter[]> weights = new ArrayList<>();

    /** {@code gates}: how many blocks of hiddenSize rows the weights have (RNN 1, GRU 3, LSTM 4). */
    Recurrent(int gates, int inputSize, int hiddenSize, int numLayers, boolean bias, boolean batchFirst,
              double dropout, boolean bidirectional) {
        if (inputSize < 1 || hiddenSize < 1 || numLayers < 1) {
            throw new IllegalArgumentException("a recurrent layer needs inputSize, hiddenSize and numLayers of at "
                                               + "least 1; got " + inputSize + ", " + hiddenSize + ", "
                                               + numLayers);
        }
        if (!(dropout >= 0 && dropout <= 1)) {
            throw new IllegalArgumentException("the dropout chance must be between 0 and 1, got " + dropout);
        }
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.numLayers = numLayers;
        this.batchFirst = batchFirst;
        this.dropout = dropout;
        this.directions = bidirectional ? 2 : 1;
        double bound = 1.0 / Math.sqrt(hiddenSize);
        for (int layer = 0; layer < numLayers; layer++) {
            int in = layer == 0 ? inputSize : hiddenSize * directions;
            for (int direction = 0; direction < directions; direction++) {
                String suffix = "_l" + layer + (direction == 1 ? "_reverse" : "");
                Parameter[] four = new Parameter[4];
                four[0] = registerParameter("weight_ih" + suffix, uniform(bound, gates * hiddenSize, in));
                four[1] = registerParameter("weight_hh" + suffix, uniform(bound, gates * hiddenSize, hiddenSize));
                if (bias) {
                    four[2] = registerParameter("bias_ih" + suffix, uniform(bound, gates * hiddenSize));
                    four[3] = registerParameter("bias_hh" + suffix, uniform(bound, gates * hiddenSize));
                }
                weights.add(four);
            }
        }
    }

    private static Parameter uniform(double bound, int... shape) {
        return Init.uniform(new Parameter(Tensor.zeros(shape)), -bound, bound);
    }

    /**
     * One step of one cell. {@code input}: the input's part of the gates, x W_ih^T + b_ih, (batch, gates * hidden);
     * {@code state}: the hidden state (and for an LSTM the cell state), changed in place to the new ones.
     */
    abstract void step(Tensor input, Tensor[] state, Parameter weightHh, Parameter biasHh);

    /** True for the LSTM, which also carries a cell state. */
    boolean hasCell() {
        return false;
    }

    /** The output of the last layer at every step, from zero starting states. */
    @Override
    public Tensor forward(Tensor input) {
        return run(input, null, null).output();
    }

    RnnOutput run(Tensor input, Tensor h0, Tensor c0) {
        boolean single = input.dim() == 2;
        if ((input.dim() != 3 && !single) || input.size(-1) != inputSize) {
            throw new IllegalArgumentException(getClass().getSimpleName() + " needs (length, batch, " + inputSize
                                               + "), (batch, length, " + inputSize + ") with batchFirst, or (length, "
                                               + inputSize + "); got " + input.shape());
        }
        Tensor x = single ? input.unsqueeze(1) : batchFirst ? input.transpose(0, 1) : input;  // (L, N, in)
        int length = x.size(0);
        int batch = x.size(1);
        Tensor hStart = start(h0, single, batch, "h0");
        Tensor cStart = hasCell() ? start(c0, single, batch, "c0") : null;
        List<Tensor> lastHidden = new ArrayList<>();
        List<Tensor> lastCell = new ArrayList<>();
        for (int layer = 0; layer < numLayers; layer++) {
            List<Tensor> outputs = new ArrayList<>();
            for (int direction = 0; direction < directions; direction++) {
                int index = layer * directions + direction;
                Parameter[] w = weights.get(index);
                Tensor gates = Functional.linear(x.reshape(length * batch, x.size(2)), w[0], w[2])
                    .reshape(length, batch, -1);
                Tensor[] state = {hStart.slice(0, index, index + 1).reshape(batch, hiddenSize),
                    cStart == null ? null : cStart.slice(0, index, index + 1).reshape(batch, hiddenSize)};
                Tensor[] steps = new Tensor[length];
                for (int i = 0; i < length; i++) {
                    int t = direction == 0 ? i : length - 1 - i;
                    step(gates.slice(0, t, t + 1).reshape(batch, -1), state, w[1], w[3]);
                    steps[t] = state[0];
                }
                outputs.add(Torch.stack(Arrays.asList(steps), 0));
                lastHidden.add(state[0]);
                lastCell.add(state[1]);
            }
            x = directions == 1 ? outputs.get(0) : Torch.cat(outputs, 2);
            if (layer < numLayers - 1 && dropout > 0) {
                x = Functional.dropout(x, dropout, isTraining());
            }
        }
        Tensor output = single ? x.squeeze(1) : batchFirst ? x.transpose(0, 1) : x;
        Tensor hidden = Torch.stack(lastHidden, 0);
        Tensor cell = hasCell() ? Torch.stack(lastCell, 0) : null;
        if (single) {
            hidden = hidden.squeeze(1);
            cell = cell == null ? null : cell.squeeze(1);
        }
        return new RnnOutput(output, hidden, cell);
    }

    /** The starting state as (layers * directions, batch, hidden): the given one, or zeros. */
    private Tensor start(Tensor given, boolean single, int batch, String name) {
        int count = numLayers * directions;
        if (given == null) {
            return Tensor.zeros(count, batch, hiddenSize);
        }
        Tensor state = single ? given.unsqueeze(1) : given;
        if (state.dim() != 3 || state.size(0) != count || state.size(1) != batch || state.size(2) != hiddenSize) {
            throw new IllegalArgumentException(name + " needs (" + count + ", " + batch + ", " + hiddenSize
                                               + "); got " + given.shape());
        }
        return state;
    }

    /** Rows {@code part * hidden} to {@code (part + 1) * hidden} of the gates: one gate. */
    Tensor gate(Tensor gates, int part) {
        return gates.slice(1, part * hiddenSize, (part + 1) * hiddenSize);
    }

    public int hiddenSize() {
        return hiddenSize;
    }
}
