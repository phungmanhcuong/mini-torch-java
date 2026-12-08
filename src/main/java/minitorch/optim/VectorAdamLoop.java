package minitorch.optim;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

/**
 * {@link AdamLoop} with the JDK's vector API: several weights per instruction. Used only when the vector module is
 * there (this class is not loaded otherwise). Same operations in the same order as the plain loop, so the same
 * numbers.
 */
final class VectorAdamLoop {
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;

    private VectorAdamLoop() {
    }

    static void run(AdamLoop s, float[] w, float[] g, float[] m, float[] v, int start, int end) {
        int lanes = SPECIES.length();
        int last = start + (end - start) / lanes * lanes;
        int i = start;
        if (s.decay() == 0f) {  // two loops, so that neither tests the decay per weight
            for (; i < last; i += lanes) {
                step(s, FloatVector.fromArray(SPECIES, g, i), w, m, v, i);
            }
        } else {
            for (; i < last; i += lanes) {
                FloatVector slope = FloatVector.fromArray(SPECIES, w, i).mul(s.decay()).add(FloatVector.fromArray(SPECIES, g, i));
                step(s, slope, w, m, v, i);
            }
        }
        s.plain(w, g, m, v, i, end);
    }

    private static void step(AdamLoop s, FloatVector slope, float[] w, float[] m, float[] v, int i) {
        FloatVector mean = FloatVector.fromArray(SPECIES, m, i).mul(s.beta1()).add(slope.mul(s.rest1()));
        FloatVector square = FloatVector.fromArray(SPECIES, v, i).mul(s.beta2()).add(slope.mul(slope).mul(s.rest2()));
        mean.intoArray(m, i);
        square.intoArray(v, i);
        FloatVector.fromArray(SPECIES, w, i).mul(s.keep()).sub(mean.mul(s.size()).div(square.sqrt().add(s.eps())))
                .intoArray(w, i);
    }
}
