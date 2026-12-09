package minitorch.nn;

import minitorch.Tensor;

/**
 * What a recurrent layer gives: the output of the last layer at every step, (length, batch, directions * hidden)
 * (batch first when the layer was made so); the hidden state after the last step of every layer and direction,
 * (layers * directions, batch, hidden); and, for an LSTM only, the cell state in the same shape (else null).
 */
public record RnnOutput(Tensor output, Tensor hidden, Tensor cell) {
}
