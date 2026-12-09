package minitorch;

import java.util.List;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * Moving, repeating, picking and placing numbers against real PyTorch: fixtures/tensor/shape.json, written by
 * tools/record_tensor_fixtures.py.
 */
class ShapeFixturesTest {
    private static final Fixtures.Cases CASES = new Fixtures.Cases();

    private static Tensor[] all(List<Tensor> parts) {
        return parts.toArray(new Tensor[0]);
    }

    static {
        CASES.one("view", a -> a.view(3, 4));
        CASES.one("expand", a -> a.expand(2, 3, 4));
        CASES.one("expand_keep", a -> a.expand(-1, 4));
        CASES.two("expand_as", Tensor::expandAs);
        CASES.one("broadcast_to", a -> a.broadcastTo(2, 2, 3));
        CASES.one("repeat", a -> a.repeat(2, 3));
        CASES.one("repeat_more_axes", a -> a.repeat(2, 1, 2));
        CASES.one("tile", a -> a.tile(2));
        CASES.one("repeat_interleave", a -> a.repeatInterleave(2, 1));
        CASES.one("flatten_range", a -> a.flatten(1, 2));
        CASES.one("flatten_negative", a -> a.flatten(-3, -2));
        CASES.one("unflatten", a -> a.unflatten(1, 2, -1));
        CASES.one("movedim", a -> a.movedim(0, 2));
        CASES.one("movedim_back", a -> a.movedim(-1, 0));
        CASES.one("swapaxes", a -> a.swapaxes(0, 2));
        CASES.one("flip", a -> a.flip(0, 2));
        CASES.one("roll", a -> a.roll(1, 1));
        CASES.one("roll_negative_two_axes", a -> a.roll(new int[] {-1, 5}, 0, 1));
        CASES.one("roll_flat", a -> a.roll(new int[] {2}));
        CASES.one("slice_step", a -> a.slice(1, 1, Integer.MAX_VALUE, 2));
        CASES.one("slice_negative", a -> a.slice(0, -3, -1, 1));
        CASES.one("slice_beyond", a -> a.slice(1, 2, 100, 3));
        CASES.one("slice_empty", a -> a.slice(1, 4, 2, 1));
        CASES.one("narrow", a -> a.narrow(1, 1, 2));
        CASES.one("narrow_negative", a -> a.narrow(0, -2, 2));
        CASES.one("select", a -> a.select(0, 1));
        CASES.one("select_negative_axis", a -> a.select(-1, -1));
        CASES.many("split", in -> all(in.get(0).split(2, 1)));
        CASES.many("split_sizes", in -> all(in.get(0).split(new int[] {1, 3, 1}, 0)));
        CASES.many("chunk", in -> all(in.get(0).chunk(3, 1)));
        CASES.many("chunk_fewer", in -> all(in.get(0).chunk(5, 0)));
        CASES.many("unbind", in -> all(in.get(0).unbind(1)));
        CASES.two("index_select_tensor", (a, i) -> a.indexSelect(0, i));
        CASES.two("gather", (a, i) -> a.gather(1, i));
        CASES.two("gather_dim0", (a, i) -> a.gather(0, i));
        CASES.two("gather_smaller", (a, i) -> a.gather(0, i));
        CASES.list("scatter", in -> in.get(0).scatter(1, in.get(1), in.get(2)));
        CASES.list("scatter_add", in -> in.get(0).scatterAdd(0, in.get(1), in.get(2)));
        CASES.two("scatter_value", (a, i) -> a.scatter(0, i, 2.5));
        CASES.list("int64_scatter_add", in -> in.get(0).scatterAdd(1, in.get(1), in.get(2)));
        CASES.two("masked_select", Tensor::maskedSelect);
        CASES.two("masked_select_broadcast", Tensor::maskedSelect);
        CASES.one("nonzero", Tensor::nonzero);
        CASES.one("bool_nonzero", Tensor::nonzero);
        CASES.one("tril", Tensor::tril);
        CASES.one("tril_k", a -> a.tril(1));
        CASES.one("triu", Tensor::triu);
        CASES.one("triu_k", a -> a.triu(-1));
        CASES.one("bool_tril", Tensor::tril);
        CASES.one("diagonal", a -> a.diagonal(0, 0, 1));
        CASES.one("diagonal_offset", a -> a.diagonal(1, 0, 2));
        CASES.one("diagonal_below", a -> a.diagonal(-1, -2, -1));
        CASES.one("diag_make", a -> a.diag(0));
        CASES.one("diag_make_above", a -> a.diag(1));
        CASES.one("diag_make_below", a -> a.diag(-2));
        CASES.one("diag_take", a -> a.diag(-1));
    }

    @TestFactory
    List<DynamicTest> everyCaseGivesWhatPyTorchGives() {
        return Fixtures.tests("tensor/shape.json", CASES);
    }
}
