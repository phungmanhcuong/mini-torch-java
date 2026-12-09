package minitorch.nn;

/**
 * The error function, which Java's Math lacks: erf(x) is the share of a bell curve (mean 0, spread 1/sqrt(2)) between
 * -x and x. The exact GELU and the cut-off bell curve of {@link Init#truncNormal} need it. Worked out with 64-bit
 * numbers, to about 14 digits.
 */
final class Erf {
    private static final double ROOT_PI = Math.sqrt(Math.PI);
    /** Below this the sum is used, above it the fraction: each is fast and exact on its own side. */
    private static final double TAIL = 3.0;

    private Erf() {
    }

    static double erf(double x) {
        double size = Math.abs(x);
        double value = size < TAIL ? sum(size) : 1.0 - tail(size);
        return x < 0 ? -value : value;
    }

    /** 1 - erf(x), exact also where erf(x) is so close to 1 that the difference would be lost. */
    static double erfc(double x) {
        return x < TAIL ? 1.0 - erf(x) : tail(x);
    }

    /** The share of the standard bell curve below x (the cumulative distribution): 0.5 at 0. */
    static double normalCdf(double x) {
        return 0.5 * erfc(-x / Math.sqrt(2.0));
    }

    /**
     * erf for 0 <= x < 3: 2/sqrt(pi) * e^(-x^2) * (x + 2x^3/3 + 4x^5/15 + ...), where each term is the one before
     * times 2x^2 / (2n + 1). Every term is positive, so nothing cancels.
     */
    private static double sum(double x) {
        double term = x;
        double total = x;
        for (int n = 1; term > 1e-17 * total; n++) {
            term *= 2.0 * x * x / (2 * n + 1);
            total += term;
        }
        return 2.0 / ROOT_PI * Math.exp(-x * x) * total;
    }

    /**
     * 1 - erf(x) for x >= 3, as the continued fraction e^(-x^2) / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) /
     * (x + ...)))), worked out from the inside.
     */
    private static double tail(double x) {
        double fraction = x;
        for (int k = 60; k >= 1; k--) {
            fraction = x + k / 2.0 / fraction;
        }
        return Math.exp(-x * x) / (ROOT_PI * fraction);
    }

    /**
     * The x with erf(x) = y, for y between -1 and 1. A first guess from a short formula (Winitzki's), then Newton's
     * steps: x moves by the miss, erf(x) - y, divided by erf's slope, 2/sqrt(pi) * e^(-x^2).
     */
    static double erfinv(double y) {
        if (!(y > -1.0 && y < 1.0)) {
            if (y == 1.0 || y == -1.0) {
                return y * Double.POSITIVE_INFINITY;
            }
            return Double.NaN;
        }
        double a = 0.147;
        double log = Math.log(1.0 - y * y);
        double middle = 2.0 / (Math.PI * a) + log / 2.0;
        double x = Math.signum(y) * Math.sqrt(Math.sqrt(middle * middle - log / a) - middle);
        for (int step = 0; step < 4; step++) {
            x -= (erf(x) - y) * ROOT_PI / 2.0 * Math.exp(x * x);
        }
        return x;
    }
}
