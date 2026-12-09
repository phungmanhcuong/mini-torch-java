package minitorch;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * The loops of {@link Rows} with the JDK's vector API: several numbers per instruction, and four running sums side
 * by side so that the processor does not wait for one addition before it starts the next.
 *
 * <p>Every loop has the form "for i below a limit, i grows by a fixed step": only then does Java treat it as a
 * counted loop, drop the bounds checks inside and run several steps side by side.
 *
 * <p>e^x is worked out here, not by {@link Math#exp}, which takes one 64-bit number at a time. The usual recipe:
 * write x as n * ln 2 + r with n a whole number and r small (at most 0.35 either way); then e^x = 2^n * e^r, where
 * e^r comes from a short polynomial and 2^n is written straight into the exponent bits of a float. The result is
 * within about one part in ten million of the true value. It is used only for x at or below 0 (softmax takes the
 * biggest score off first, silu takes e^-|x|); below -87.3, where 2^n no longer fits a normal float, the result is 0.
 */
final class VectorRows {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final int LANES = SPECIES.length();
    private static final float LOG2_E = 1.44269504088896341f;
    private static final float ROUNDER = 12582912f;  // 1.5 * 2^23: adding it rounds a small float to a whole number
    private static final int ROUNDER_BITS = Float.floatToRawIntBits(ROUNDER);
    private static final float LN2_HIGH = 0.693359375f;  // ln 2 in two parts, so that n * ln 2 loses no bits
    private static final float LN2_LOW = -2.12194440e-4f;
    private static final float SMALLEST = -87.33654f;  // below this, e^x is not a normal 32-bit number any more

    private VectorRows() {
    }

    /** e^x for every lane; x must be at most 0 (NaN stays NaN, anything below -87.3 gives 0). */
    private static FloatVector exp(FloatVector x) {
        FloatVector shifted = x.fma(FloatVector.broadcast(SPECIES, LOG2_E), FloatVector.broadcast(SPECIES, ROUNDER));
        FloatVector n = shifted.sub(ROUNDER);  // x / ln 2, rounded to a whole number
        FloatVector r = n.fma(FloatVector.broadcast(SPECIES, -LN2_HIGH), x);
        r = n.fma(FloatVector.broadcast(SPECIES, -LN2_LOW), r);
        FloatVector p = FloatVector.broadcast(SPECIES, 1.9875691500e-4f);
        p = p.fma(r, FloatVector.broadcast(SPECIES, 1.3981999507e-3f));
        p = p.fma(r, FloatVector.broadcast(SPECIES, 8.3334519073e-3f));
        p = p.fma(r, FloatVector.broadcast(SPECIES, 4.1665795894e-2f));
        p = p.fma(r, FloatVector.broadcast(SPECIES, 1.6666665459e-1f));
        p = p.fma(r, FloatVector.broadcast(SPECIES, 5.0000001201e-1f));
        FloatVector eToR = p.fma(r.mul(r), r.add(1f));
        // The whole number n sits in the low bits of `shifted`; n + 127 moved to the exponent bits is the float 2^n.
        IntVector exponent = shifted.reinterpretAsInts().sub(ROUNDER_BITS).add(127).lanewise(VectorOperators.LSHL, 23);
        FloatVector result = eToR.mul(exponent.reinterpretAsFloats());
        return result.blend(0f, x.compare(VectorOperators.LT, SMALLEST));
    }

    static float max(float[] x, int at, int n) {
        int i = 0;
        float top = Float.NEGATIVE_INFINITY;
        if (n >= LANES) {
            FloatVector tops = FloatVector.fromArray(SPECIES, x, at);
            for (i = LANES; i < n - n % LANES; i += LANES) {
                tops = tops.max(FloatVector.fromArray(SPECIES, x, at + i));
            }
            float[] lanes = new float[LANES];
            tops.intoArray(lanes, 0);
            for (float lane : lanes) {
                top = Math.max(top, lane);
            }
        }
        for (; i < n; i++) {
            top = Math.max(top, x[at + i]);
        }
        return top;
    }

    /**
     * The sum of e^(x - shift); every x - shift must be at most 0. One e^x per pass of the loop, on purpose: Java
     * builds the whole recipe into the loop only if it appears there once.
     */
    static double sumExp(float[] x, int at, int n, float shift) {
        FloatVector sums = FloatVector.zero(SPECIES);
        int i = 0;
        for (int end = n - n % LANES; i < end; i += LANES) {
            sums = sums.add(exp(FloatVector.fromArray(SPECIES, x, at + i).sub(shift)));
        }
        double sum = total(sums);
        for (; i < n; i++) {
            sum += Math.exp(x[at + i] - shift);
        }
        return sum;
    }

    /** y = e^(x - shift) * scale; every x - shift must be at most 0. */
    static void expScaled(float[] x, int at, int n, float shift, float scale, float[] y, int yAt) {
        int i = 0;
        for (int end = n - n % LANES; i < end; i += LANES) {
            exp(FloatVector.fromArray(SPECIES, x, at + i).sub(shift)).mul(scale).intoArray(y, yAt + i);
        }
        for (; i < n; i++) {
            y[yAt + i] = (float) (Math.exp(x[at + i] - shift) * scale);
        }
    }

    /** The sum of (x - shift) squared. */
    static double sumSquares(float[] x, int at, int n, float shift) {
        FloatVector s0 = FloatVector.zero(SPECIES);
        FloatVector s1 = s0;
        FloatVector s2 = s0;
        FloatVector s3 = s0;
        int i = 0;
        for (int end = n - n % (4 * LANES); i < end; i += 4 * LANES) {
            FloatVector a = FloatVector.fromArray(SPECIES, x, at + i).sub(shift);
            FloatVector b = FloatVector.fromArray(SPECIES, x, at + i + LANES).sub(shift);
            FloatVector c = FloatVector.fromArray(SPECIES, x, at + i + 2 * LANES).sub(shift);
            FloatVector d = FloatVector.fromArray(SPECIES, x, at + i + 3 * LANES).sub(shift);
            s0 = a.fma(a, s0);
            s1 = b.fma(b, s1);
            s2 = c.fma(c, s2);
            s3 = d.fma(d, s3);
        }
        double sum = total(s0, s1, s2, s3);
        for (; i < n; i++) {
            double moved = x[at + i] - shift;
            sum += moved * moved;
        }
        return sum;
    }

    static double sum(float[] x, int at, int n) {
        FloatVector s0 = FloatVector.zero(SPECIES);
        FloatVector s1 = s0;
        FloatVector s2 = s0;
        FloatVector s3 = s0;
        int i = 0;
        for (int end = n - n % (4 * LANES); i < end; i += 4 * LANES) {
            s0 = s0.add(FloatVector.fromArray(SPECIES, x, at + i));
            s1 = s1.add(FloatVector.fromArray(SPECIES, x, at + i + LANES));
            s2 = s2.add(FloatVector.fromArray(SPECIES, x, at + i + 2 * LANES));
            s3 = s3.add(FloatVector.fromArray(SPECIES, x, at + i + 3 * LANES));
        }
        double sum = total(s0, s1, s2, s3);
        for (; i < n; i++) {
            sum += x[at + i];
        }
        return sum;
    }

    /** The sum of a * b. */
    static double dot(float[] a, int aAt, float[] b, int bAt, int n) {
        FloatVector s0 = FloatVector.zero(SPECIES);
        FloatVector s1 = s0;
        FloatVector s2 = s0;
        FloatVector s3 = s0;
        int i = 0;
        for (int end = n - n % (4 * LANES); i < end; i += 4 * LANES) {
            s0 = FloatVector.fromArray(SPECIES, a, aAt + i).fma(FloatVector.fromArray(SPECIES, b, bAt + i), s0);
            s1 = FloatVector.fromArray(SPECIES, a, aAt + i + LANES)
                .fma(FloatVector.fromArray(SPECIES, b, bAt + i + LANES), s1);
            s2 = FloatVector.fromArray(SPECIES, a, aAt + i + 2 * LANES)
                .fma(FloatVector.fromArray(SPECIES, b, bAt + i + 2 * LANES), s2);
            s3 = FloatVector.fromArray(SPECIES, a, aAt + i + 3 * LANES)
                .fma(FloatVector.fromArray(SPECIES, b, bAt + i + 3 * LANES), s3);
        }
        double sum = total(s0, s1, s2, s3);
        for (; i < n; i++) {
            sum += (double) a[aAt + i] * b[bAt + i];
        }
        return sum;
    }

    private static double total(FloatVector s0, FloatVector s1, FloatVector s2, FloatVector s3) {
        return total(s0.add(s1).add(s2.add(s3)));
    }

    /** The lanes of one vector added up (written out: Java 17 does not always compile reduceLanes well). */
    private static double total(FloatVector sums) {
        float[] lanes = new float[LANES];
        sums.intoArray(lanes, 0);
        double sum = 0;
        for (float lane : lanes) {
            sum += lane;
        }
        return sum;
    }

    /** y = (x - shift) * scale. */
    static void shiftScale(float[] x, int at, int n, float shift, float scale, float[] y, int yAt) {
        int i = 0;
        for (int end = n - n % LANES; i < end; i += LANES) {
            FloatVector.fromArray(SPECIES, x, at + i).sub(shift).mul(scale).intoArray(y, yAt + i);
        }
        for (; i < n; i++) {
            y[yAt + i] = (x[at + i] - shift) * scale;
        }
    }

    /** y = x * w + b, with w and b (which may be null) read from their start. */
    static void scaleByWeights(float[] x, int at, int n, float[] w, float[] b, float[] y, int yAt) {
        int i = 0;
        if (b == null) {  // two loops, not one with a choice inside: a choice between two vectors costs a lot
            for (int end = n - n % LANES; i < end; i += LANES) {
                FloatVector.fromArray(SPECIES, x, at + i).mul(FloatVector.fromArray(SPECIES, w, i)).intoArray(y, yAt + i);
            }
        } else {
            for (int end = n - n % LANES; i < end; i += LANES) {
                FloatVector.fromArray(SPECIES, x, at + i)
                    .fma(FloatVector.fromArray(SPECIES, w, i), FloatVector.fromArray(SPECIES, b, i)).intoArray(y, yAt + i);
            }
        }
        for (; i < n; i++) {
            y[yAt + i] = x[at + i] * w[i] + (b == null ? 0f : b[i]);
        }
    }

    /** y = scale * (g * w - a - normed * b): the gradient of a norm's input, one row. */
    static void normGradient(float[] g, int at, int n, float[] w, float[] normed, float scale, float a, float b,
                             float[] y) {
        int i = 0;
        for (int end = n - n % LANES; i < end; i += LANES) {
            FloatVector gw = FloatVector.fromArray(SPECIES, g, at + i).mul(FloatVector.fromArray(SPECIES, w, i));
            gw.sub(a).sub(FloatVector.fromArray(SPECIES, normed, at + i).mul(b)).mul(scale).intoArray(y, at + i);
        }
        for (; i < n; i++) {
            y[at + i] = scale * (g[at + i] * w[i] - a - normed[at + i] * b);
        }
    }

    /** sums += x, with the running sums read and written from their start. */
    static void addTo(float[] x, int at, int n, float[] sums) {
        int i = 0;
        for (int end = n - n % LANES; i < end; i += LANES) {
            FloatVector.fromArray(SPECIES, x, at + i).add(FloatVector.fromArray(SPECIES, sums, i)).intoArray(sums, i);
        }
        for (; i < n; i++) {
            sums[i] += x[at + i];
        }
    }

    /**
     * One visit of a row for the gradient of a norm: adds g to sumBias (unless it is null) and g * normed to
     * sumWeight, puts the sum of g * w into dots[0] and the sum of g * w * normed into dots[1].
     */
    static void normSums(float[] g, int at, int n, float[] w, float[] normed, float[] sumBias, float[] sumWeight,
                         double[] dots) {
        FloatVector gw = FloatVector.zero(SPECIES);
        FloatVector gwNormed = FloatVector.zero(SPECIES);
        int i = 0;
        if (sumBias == null) {
            for (int end = n - n % LANES; i < end; i += LANES) {
                FloatVector gradient = FloatVector.fromArray(SPECIES, g, at + i);
                FloatVector norm = FloatVector.fromArray(SPECIES, normed, at + i);
                FloatVector weighted = gradient.mul(FloatVector.fromArray(SPECIES, w, i));
                gw = gw.add(weighted);
                gwNormed = weighted.fma(norm, gwNormed);
                gradient.fma(norm, FloatVector.fromArray(SPECIES, sumWeight, i)).intoArray(sumWeight, i);
            }
        } else {
            for (int end = n - n % LANES; i < end; i += LANES) {
                FloatVector gradient = FloatVector.fromArray(SPECIES, g, at + i);
                FloatVector norm = FloatVector.fromArray(SPECIES, normed, at + i);
                FloatVector weighted = gradient.mul(FloatVector.fromArray(SPECIES, w, i));
                gw = gw.add(weighted);
                gwNormed = weighted.fma(norm, gwNormed);
                gradient.fma(norm, FloatVector.fromArray(SPECIES, sumWeight, i)).intoArray(sumWeight, i);
                gradient.add(FloatVector.fromArray(SPECIES, sumBias, i)).intoArray(sumBias, i);
            }
        }
        dots[0] = total(gw);
        dots[1] = total(gwNormed);
        for (; i < n; i++) {
            double weighted = (double) g[at + i] * w[i];
            dots[0] += weighted;
            dots[1] += weighted * normed[at + i];
            sumWeight[i] += g[at + i] * normed[at + i];
            if (sumBias != null) {
                sumBias[i] += g[at + i];
            }
        }
    }

    /**
     * sigmoid(x) = 1 / (1 + e^-x), from e^-|x| so that e^x is only taken of a number at or below 0: for x below 0 it
     * is e^x / (1 + e^x), the same value without an overflow. Worked out as top * (1 / (1 + e)), as in
     * {@link #siluSlope}, so that a gradient that needs both takes one division.
     */
    private static FloatVector sigmoid(FloatVector x) {
        FloatVector e = exp(x.abs().neg());
        FloatVector top = FloatVector.broadcast(SPECIES, 1f).blend(e, x.compare(VectorOperators.LT, 0f));
        return top.mul(FloatVector.broadcast(SPECIES, 1f).div(e.add(1f)));
    }

    /**
     * y = x * sigmoid(x) for the numbers from start to end. The last few numbers go through the same vector steps
     * under a mask, so each number gets the same result however the loop is split between threads.
     */
    static void silu(float[] x, float[] y, int start, int end) {
        int i = start;
        for (int full = end - (end - start) % LANES; i < full; i += LANES) {
            FloatVector v = FloatVector.fromArray(SPECIES, x, i);
            v.mul(sigmoid(v)).intoArray(y, i);
        }
        if (i < end) {
            VectorMask<Float> in = SPECIES.indexInRange(i, end);
            FloatVector v = FloatVector.fromArray(SPECIES, x, i, in);
            v.mul(sigmoid(v)).intoArray(y, i, in);
        }
    }

    /** The gradient of silu: back = g * (s + x * s * (1 - s)) with s = sigmoid(x), for the numbers from start to end. */
    static void siluBack(float[] g, float[] x, float[] back, int start, int end) {
        int i = start;
        for (int full = end - (end - start) % LANES; i < full; i += LANES) {
            siluSlope(FloatVector.fromArray(SPECIES, x, i)).mul(FloatVector.fromArray(SPECIES, g, i)).intoArray(back, i);
        }
        if (i < end) {
            VectorMask<Float> in = SPECIES.indexInRange(i, end);
            FloatVector slope = siluSlope(FloatVector.fromArray(SPECIES, x, i, in));
            slope.mul(FloatVector.fromArray(SPECIES, g, i, in)).intoArray(back, i, in);
        }
    }

    /** s + x * s * (1 - s), with 1 - s = sigmoid(-x) worked out from the same e^-|x|, not by a subtraction from 1. */
    private static FloatVector siluSlope(FloatVector x) {
        FloatVector e = exp(x.abs().neg());
        FloatVector one = FloatVector.broadcast(SPECIES, 1f);
        VectorMask<Float> below = x.compare(VectorOperators.LT, 0f);
        FloatVector part = one.div(e.add(1f));
        FloatVector s = one.blend(e, below).mul(part);
        FloatVector rest = e.blend(one, below).mul(part);
        return x.mul(s).mul(rest).add(s);
    }
}
