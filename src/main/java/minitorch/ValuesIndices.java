package minitorch;

/**
 * Numbers and their places, as {@code max(dim)}, {@code min(dim)}, {@code sort} and {@code topk} give them (PyTorch:
 * the named tuple {@code torch.return_types.max(values, indices)}). The places are an INT64 tensor; the gradient flows
 * through {@code values} only.
 */
public record ValuesIndices(Tensor values, Tensor indices) {
}
