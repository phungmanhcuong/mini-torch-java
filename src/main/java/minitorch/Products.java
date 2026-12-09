package minitorch;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The strict matrix products and Einstein sums (PyTorch: {@code torch.mm}, {@code bmm}, {@code mv}, {@code dot},
 * {@code outer}, {@code trace}, {@code einsum}). They are written with {@link Tensor#matmul}, permute, reshape, sum
 * and diagonal, so they use the fast matrix product and their gradients come from those operations.
 */
final class Products {
    private Products() {
    }

    private static void axes(Tensor x, int rank, String operation, String side) {
        if (x.dim() != rank) {
            throw new IllegalArgumentException(operation + " needs " + side + " of " + rank + " axes; it has shape "
                                               + x.shape());
        }
    }

    /** Two tables (PyTorch: {@code torch.mm}): no broadcasting, no one-axis sides. */
    static Tensor mm(Tensor a, Tensor b) {
        axes(a, 2, "mm", "a first table");
        axes(b, 2, "mm", "a second table");
        return a.matmul(b);
    }

    /** Two stacks of tables with the same count (PyTorch: {@code torch.bmm}): no broadcasting. */
    static Tensor bmm(Tensor a, Tensor b) {
        axes(a, 3, "bmm", "a first stack");
        axes(b, 3, "bmm", "a second stack");
        if (a.size(0) != b.size(0)) {
            throw new IllegalArgumentException("bmm needs stacks of the same count: " + a.shape() + " and "
                                               + b.shape());
        }
        return a.matmul(b);
    }

    /** A table times a vector (PyTorch: {@code torch.mv}). */
    static Tensor mv(Tensor a, Tensor v) {
        axes(a, 2, "mv", "a table");
        axes(v, 1, "mv", "a vector");
        return a.matmul(v);
    }

    /** The sum of the products of two vectors of one length (PyTorch: {@code torch.dot}). */
    static Tensor dot(Tensor a, Tensor b) {
        axes(a, 1, "dot", "a first vector");
        axes(b, 1, "dot", "a second vector");
        if (a.size(0) != b.size(0)) {
            throw new IllegalArgumentException("dot needs vectors of one length: " + a.size(0) + " and " + b.size(0));
        }
        return a.matmul(b);
    }

    /** Every product of a number of a with a number of b: a table (PyTorch: {@code torch.outer}). */
    static Tensor outer(Tensor a, Tensor b) {
        axes(a, 1, "outer", "a first vector");
        axes(b, 1, "outer", "a second vector");
        return a.unsqueeze(1).mul(b.unsqueeze(0));
    }

    /** The sum of the main diagonal of a table (PyTorch: {@code torch.trace}). */
    static Tensor trace(Tensor a) {
        axes(a, 2, "trace", "a table");
        return a.diagonal(0, 0, 1).sum();
    }

    // ----- einsum

    /** A tensor with one letter per axis. */
    private record Term(Tensor x, String letters) {
    }

    /**
     * Einstein sums (PyTorch: {@code torch.einsum("bij,bjk->bik", a, b)}): each input names its axes with letters;
     * a letter in several inputs means those axes go together; a letter missing from the output is summed over; a
     * letter twice in one input takes the diagonal. Without "->", the output is the letters that appear once, in
     * alphabetical order. "..." stands for the axes that are not named, lined up from the right. Axes of size 1
     * broadcast against the same letter elsewhere.
     */
    static Tensor einsum(String equation, Tensor... inputs) {
        String spec = equation.replace(" ", "");
        int arrow = spec.indexOf("->");
        String left = arrow < 0 ? spec : spec.substring(0, arrow);
        String[] parts = left.split(",", -1);
        if (parts.length != inputs.length) {
            throw new IllegalArgumentException("einsum: the equation names " + parts.length + " inputs, "
                                               + inputs.length + " were given");
        }
        int ellipsis = 0;
        for (int t = 0; t < parts.length; t++) {
            if (parts[t].contains("...")) {
                ellipsis = Math.max(ellipsis, inputs[t].dim() - (parts[t].length() - 3));
            }
        }
        String dots = ellipsisLetters(ellipsis);
        List<Term> terms = new ArrayList<>();
        Map<Character, Integer> count = new LinkedHashMap<>();
        for (int t = 0; t < parts.length; t++) {
            String letters = expand(parts[t], inputs[t].dim(), dots);
            if (letters.length() != inputs[t].dim()) {
                throw new IllegalArgumentException("einsum: \"" + parts[t] + "\" names " + letters.length()
                                                   + " axes, the input has " + inputs[t].dim());
            }
            for (char c : letters.toCharArray()) {
                if (!Character.isLetter(c)) {
                    throw new IllegalArgumentException("einsum: '" + c + "' is not a letter");
                }
                count.merge(c, 1, Integer::sum);
            }
            terms.add(diagonals(new Term(inputs[t], letters)));
        }
        String out;
        if (arrow >= 0) {
            out = expand(spec.substring(arrow + 2), -1, dots);
            for (char c : out.toCharArray()) {
                if (!count.containsKey(c) || out.indexOf(c) != out.lastIndexOf(c)) {
                    throw new IllegalArgumentException("einsum: the output letter '" + c + "' is unknown or twice");
                }
            }
        } else {
            StringBuilder once = new StringBuilder(dots);
            count.keySet().stream().filter(c -> count.get(c) == 1 && dots.indexOf(c) < 0).sorted()
                .forEach(once::append);
            out = once.toString();
        }
        Map<Character, Integer> sizes = sizes(terms);
        terms = broadcast(terms, sizes);
        Term result = terms.get(0);
        for (int t = 1; t < terms.size(); t++) {
            StringBuilder needed = new StringBuilder(out);
            for (int u = t + 1; u < terms.size(); u++) {
                needed.append(terms.get(u).letters());
            }
            result = pair(result, terms.get(t), needed.toString());
        }
        result = sumAway(result, out);
        return arrange(result, out);
    }

    /** Stand-ins for the axes of "...": letters that an equation cannot use (Greek ones). */
    private static String ellipsisLetters(int count) {
        StringBuilder letters = new StringBuilder();
        for (int i = 0; i < count; i++) {
            letters.append((char) ('α' + i));
        }
        return letters.toString();
    }

    /** The letters of a part with "..." replaced by the last {@code rank - named} stand-ins. */
    private static String expand(String part, int rank, String dots) {
        int at = part.indexOf("...");
        if (at < 0) {
            return part;
        }
        int named = part.length() - 3;
        String mine = rank < 0 ? dots : dots.substring(dots.length() - Math.max(0, rank - named));
        return part.substring(0, at) + mine + part.substring(at + 3);
    }

    /** A letter twice in one input: the diagonal of those two axes, as one axis of that letter. */
    private static Term diagonals(Term term) {
        String letters = term.letters();
        for (int i = 0; i < letters.length(); i++) {
            int j = letters.indexOf(letters.charAt(i), i + 1);
            if (j > 0) {
                Tensor diagonal = term.x().diagonal(0, i, j);  // the two axes go; the diagonal is the last axis
                String rest = letters.substring(0, i) + letters.substring(i + 1, j) + letters.substring(j + 1)
                              + letters.charAt(i);
                return diagonals(new Term(diagonal, rest));
            }
        }
        return term;
    }

    /** The size of each letter: the one that is not 1; two different sizes other than 1 are refused. */
    private static Map<Character, Integer> sizes(List<Term> terms) {
        Map<Character, Integer> sizes = new LinkedHashMap<>();
        for (Term term : terms) {
            for (int d = 0; d < term.letters().length(); d++) {
                char c = term.letters().charAt(d);
                int size = term.x().size(d);
                Integer before = sizes.get(c);
                if (before != null && before != size && before != 1 && size != 1) {
                    throw new IllegalArgumentException("einsum: '" + c + "' has sizes " + before + " and " + size);
                }
                sizes.put(c, before == null || before == 1 ? size : before);
            }
        }
        return sizes;
    }

    /** Axes of size 1 grown to the size of their letter. */
    private static List<Term> broadcast(List<Term> terms, Map<Character, Integer> sizes) {
        List<Term> grown = new ArrayList<>();
        for (Term term : terms) {
            int[] want = new int[term.letters().length()];
            boolean change = false;
            for (int d = 0; d < want.length; d++) {
                want[d] = sizes.get(term.letters().charAt(d));
                change |= want[d] != term.x().size(d);
            }
            grown.add(change ? new Term(term.x().expand(want), term.letters()) : term);
        }
        return grown;
    }

    /** The axes whose letters are not in {@code keep} summed over. */
    private static Term sumAway(Term term, String keep) {
        List<Integer> gone = new ArrayList<>();
        StringBuilder rest = new StringBuilder();
        for (int d = 0; d < term.letters().length(); d++) {
            char c = term.letters().charAt(d);
            if (keep.indexOf(c) < 0) {
                gone.add(d);
            } else {
                rest.append(c);
            }
        }
        if (gone.isEmpty()) {
            return term;
        }
        return new Term(term.x().sum(gone.stream().mapToInt(Integer::intValue).toArray(), false), rest.toString());
    }

    /** The axes put in the order of {@code letters}. */
    private static Tensor arrange(Term term, String letters) {
        int[] order = new int[letters.length()];
        for (int d = 0; d < order.length; d++) {
            order[d] = term.letters().indexOf(letters.charAt(d));
        }
        boolean same = true;
        for (int d = 0; d < order.length; d++) {
            same &= order[d] == d;
        }
        return same ? term.x() : term.x().permute(order);
    }

    private static String only(String letters, String from, String notIn, boolean inOther, String other) {
        StringBuilder kept = new StringBuilder();
        for (char c : letters.toCharArray()) {
            if (from.indexOf(c) >= 0 && (other.indexOf(c) >= 0) == inOther && notIn.indexOf(c) < 0) {
                kept.append(c);
            }
        }
        return kept.toString();
    }

    private static int product(Term term, String letters) {
        int size = 1;
        for (char c : letters.toCharArray()) {
            size *= term.x().size(term.letters().indexOf(c));
        }
        return size;
    }

    private static int[] sizesOf(Term term, String letters) {
        int[] sizes = new int[letters.length()];
        for (int d = 0; d < sizes.length; d++) {
            sizes[d] = term.x().size(term.letters().indexOf(letters.charAt(d)));
        }
        return sizes;
    }

    /**
     * Two terms as one batched matrix product: letters in both that are still needed are the batch, letters in both
     * that are not are summed by the product, letters of one side only stay as rows or columns.
     */
    private static Term pair(Term a, Term b, String needed) {
        a = sumAway(a, b.letters() + needed);
        b = sumAway(b, a.letters() + needed);
        String batch = only(a.letters(), b.letters(), "", true, needed);
        String contracted = only(a.letters(), b.letters(), batch, true, a.letters());
        String rows = only(a.letters(), a.letters(), batch + contracted, false, b.letters());
        String cols = only(b.letters(), b.letters(), batch + contracted, false, a.letters());
        Tensor left = arrange(a, batch + rows + contracted)
            .reshape(product(a, batch), product(a, rows), product(a, contracted));
        Tensor right = arrange(b, batch + contracted + cols)
            .reshape(product(b, batch), product(b, contracted), product(b, cols));
        int[] batchSizes = sizesOf(a, batch);
        int[] rowSizes = sizesOf(a, rows);
        int[] colSizes = sizesOf(b, cols);
        int[] shape = new int[batchSizes.length + rowSizes.length + colSizes.length];
        System.arraycopy(batchSizes, 0, shape, 0, batchSizes.length);
        System.arraycopy(rowSizes, 0, shape, batchSizes.length, rowSizes.length);
        System.arraycopy(colSizes, 0, shape, batchSizes.length + rowSizes.length, colSizes.length);
        Tensor product = left.matmul(right).reshape(shape);
        return new Term(product, batch + rows + cols);
    }
}
