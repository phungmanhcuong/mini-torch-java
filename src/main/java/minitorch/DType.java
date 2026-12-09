package minitorch;

/**
 * The kind of number a tensor holds (PyTorch: {@code torch.dtype}): {@code torch.float32} is {@code DType.FLOAT32}.
 *
 * <p>They are listed from the smallest to the biggest. When two kinds meet in one operation, the result has the
 * bigger one ("type promotion", as in PyTorch): a whole number plus a 32-bit float is a 32-bit float.
 *
 * <p>What differs from PyTorch: a FLOAT32 tensor keeps a {@code float[]}; every other kind keeps its numbers as
 * 64-bit floats and the kind says how they are read. So an INT64 tensor holds whole numbers exactly up to 2^53
 * (9,007,199,254,740,992), not up to 2^63, and does not wrap around when it overflows.
 */
public enum DType {
    /** True or false (PyTorch: {@code torch.bool}), kept as 1 or 0. */
    BOOL,
    /** Whole numbers (PyTorch: {@code torch.int64}, {@code torch.long}). */
    INT64,
    /** 32-bit floating-point numbers, PyTorch's default (PyTorch: {@code torch.float32}, {@code torch.float}). */
    FLOAT32,
    /** 64-bit floating-point numbers (PyTorch: {@code torch.float64}, {@code torch.double}). */
    FLOAT64;

    /** Whether the numbers can have a fraction: only such a tensor can want a gradient. */
    public boolean isFloatingPoint() {
        return this == FLOAT32 || this == FLOAT64;
    }

    /** The kind of the result when this kind and another meet: the bigger of the two (PyTorch: promote_types). */
    public DType promote(DType other) {
        return compareTo(other) >= 0 ? this : other;
    }

    /** This kind if it has fractions, FLOAT32 otherwise: the result kind of exp, sqrt, mean or a true division. */
    public DType orFloat() {
        return isFloatingPoint() ? this : FLOAT32;
    }

    /** This kind, or INT64 for BOOL: the result kind of adding up or counting. */
    public DType orInt() {
        return this == BOOL ? INT64 : this;
    }

    /**
     * A number as this kind keeps it: 1 or 0 for BOOL (anything but 0 is true, a NaN too), the whole part for
     * INT64 (toward 0; a NaN becomes 0), the nearest 32-bit float for FLOAT32.
     */
    public double cast(double value) {
        switch (this) {
            case BOOL:
                return value != 0.0 ? 1.0 : 0.0;
            case INT64:
                return Double.isNaN(value) ? 0.0 : (double) (long) value;
            case FLOAT32:
                return (float) value;
            default:
                return value;
        }
    }
}
