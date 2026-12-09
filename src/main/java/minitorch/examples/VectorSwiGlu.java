package minitorch.examples;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * {@link SwiGlu} with the JDK's vector API. Used only when the vector module is there (this class is not loaded
 * otherwise). The steps are those of the library's vector silu and its gradient, in the same order, so the numbers
 * are the same; e^x is the library's too (one part in ten million, for x at or below 0), with its polynomial read
 * from a table. The last few numbers of a piece go through the same steps under a mask.
 */
final class VectorSwiGlu {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final int LANES = SPECIES.length();
    private static final float LOG2_E = 1.44269504088896341f;
    private static final float ROUNDER = 12582912f;
    private static final int ROUNDER_BITS = Float.floatToRawIntBits(ROUNDER);
    private static final float LN2_HIGH = 0.693359375f;
    private static final float LN2_LOW = -2.12194440e-4f;
    private static final float SMALLEST = -87.33654f;
    /** e^r - 1 - r = r^2 * p(r) for small r; p's factors, from the highest power down. */
    private static final float[] POLYNOMIAL = {1.9875691500e-4f, 1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f,
                                               1.6666665459e-1f, 5.0000001201e-1f};

    private VectorSwiGlu() {
    }

    /** e^x for x at or below 0 (below -87.3: 0). */
    private static FloatVector exp(FloatVector x) {
        FloatVector shifted = x.fma(FloatVector.broadcast(SPECIES, LOG2_E), FloatVector.broadcast(SPECIES, ROUNDER));
        FloatVector whole = shifted.sub(ROUNDER);
        FloatVector r = whole.fma(FloatVector.broadcast(SPECIES, -LN2_HIGH), x);
        r = whole.fma(FloatVector.broadcast(SPECIES, -LN2_LOW), r);
        FloatVector p = FloatVector.broadcast(SPECIES, POLYNOMIAL[0]);
        for (int k = 1; k < POLYNOMIAL.length; k++) {
            p = p.fma(r, FloatVector.broadcast(SPECIES, POLYNOMIAL[k]));
        }
        FloatVector power = shifted.reinterpretAsInts().sub(ROUNDER_BITS).add(127).lanewise(VectorOperators.LSHL, 23)
                                   .reinterpretAsFloats();
        return p.fma(r.mul(r), r.add(1f)).mul(power).blend(0f, x.compare(VectorOperators.LT, SMALLEST));
    }

    /** silu(x) * u for one vector of numbers. */
    private static FloatVector gated(FloatVector x, FloatVector u) {
        FloatVector e = exp(x.abs().neg());
        FloatVector top = FloatVector.broadcast(SPECIES, 1f).blend(e, x.compare(VectorOperators.LT, 0f));
        return x.mul(top.mul(FloatVector.broadcast(SPECIES, 1f).div(e.add(1f)))).mul(u);
    }

    static void forward(float[] x, float[] u, float[] y, int start, int end) {
        int i = start;
        for (int full = end - (end - start) % LANES; i < full; i += LANES) {
            gated(FloatVector.fromArray(SPECIES, x, i), FloatVector.fromArray(SPECIES, u, i)).intoArray(y, i);
        }
        if (i < end) {
            VectorMask<Float> in = SPECIES.indexInRange(i, end);
            gated(FloatVector.fromArray(SPECIES, x, i, in), FloatVector.fromArray(SPECIES, u, i, in)).intoArray(y, i, in);
        }
    }

    static void backward(float[] g, float[] x, float[] u, float[] forGate, float[] forUp, int start, int end) {
        int i = start;
        for (int full = end - (end - start) % LANES; i < full; i += LANES) {
            backOne(FloatVector.fromArray(SPECIES, g, i), FloatVector.fromArray(SPECIES, x, i),
                    FloatVector.fromArray(SPECIES, u, i), forGate, forUp, i, null);
        }
        if (i < end) {
            VectorMask<Float> in = SPECIES.indexInRange(i, end);
            backOne(FloatVector.fromArray(SPECIES, g, i, in), FloatVector.fromArray(SPECIES, x, i, in),
                    FloatVector.fromArray(SPECIES, u, i, in), forGate, forUp, i, in);
        }
    }

    /** One vector of both gradients; {@code in} is null for a whole vector, else the lanes to write. */
    private static void backOne(FloatVector gs, FloatVector xs, FloatVector us, float[] forGate, float[] forUp, int i,
                                VectorMask<Float> in) {
        FloatVector e = exp(xs.abs().neg());
        FloatVector one = FloatVector.broadcast(SPECIES, 1f);
        VectorMask<Float> below = xs.compare(VectorOperators.LT, 0f);
        FloatVector part = one.div(e.add(1f));
        FloatVector s = one.blend(e, below).mul(part);
        FloatVector silu = xs.mul(s);
        FloatVector slope = silu.mul(e.blend(one, below).mul(part)).add(s);
        FloatVector gateGrad = slope.mul(gs.mul(us));
        FloatVector upGrad = gs.mul(silu);
        if (in == null) {
            gateGrad.intoArray(forGate, i);
            upGrad.intoArray(forUp, i);
        } else {
            gateGrad.intoArray(forGate, i, in);
            upGrad.intoArray(forUp, i, in);
        }
    }
}
