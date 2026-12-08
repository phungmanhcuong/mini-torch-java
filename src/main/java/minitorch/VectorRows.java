package minitorch;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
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
 * biggest score off first); below -87.3, where 2^n no longer fits a normal float, the result is 0.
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

    /** The sum of a * b * c. */
    static double dot(float[] a, int aAt, float[] b, int bAt, float[] c, int cAt, int n) {
        FloatVector s0 = FloatVector.zero(SPECIES);
        FloatVector s1 = s0;
        int i = 0;
        for (int end = n - n % (2 * LANES); i < end; i += 2 * LANES) {
            s0 = FloatVector.fromArray(SPECIES, a, aAt + i).mul(FloatVector.fromArray(SPECIES, b, bAt + i))
                .fma(FloatVector.fromArray(SPECIES, c, cAt + i), s0);
            s1 = FloatVector.fromArray(SPECIES, a, aAt + i + LANES).mul(FloatVector.fromArray(SPECIES, b, bAt + i + LANES))
                .fma(FloatVector.fromArray(SPECIES, c, cAt + i + LANES), s1);
        }
        double sum = total(s0.add(s1));
        for (; i < n; i++) {
            sum += (double) a[aAt + i] * b[bAt + i] * c[cAt + i];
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

    /** sums += x, and, if {@code products} is given, products += x * other. */
    static void addTo(float[] x, int at, int n, float[] sums, float[] other, float[] products) {
        int i = 0;
        if (sums != null) {
            for (int end = n - n % LANES; i < end; i += LANES) {
                FloatVector.fromArray(SPECIES, x, at + i).add(FloatVector.fromArray(SPECIES, sums, i)).intoArray(sums, i);
            }
        }
        int done = i;
        if (products != null) {
            for (i = 0; i < n - n % LANES; i += LANES) {
                FloatVector.fromArray(SPECIES, x, at + i)
                    .fma(FloatVector.fromArray(SPECIES, other, at + i), FloatVector.fromArray(SPECIES, products, i))
                    .intoArray(products, i);
            }
            done = i;
        }
        i = done;
        for (; i < n; i++) {
            if (sums != null) {
                sums[i] += x[at + i];
            }
            if (products != null) {
                products[i] += x[at + i] * other[at + i];
            }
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
}
