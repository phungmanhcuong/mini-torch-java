package minitorch;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/** Strict matrix products and einsum against real PyTorch: fixtures/tensor/products.json. */
class ProductFixturesTest {
    private static final Fixtures.Cases CASES = new Fixtures.Cases();

    static {
        CASES.two("mm", Tensor::mm);
        CASES.two("bmm", Tensor::bmm);
        CASES.two("mv", Tensor::mv);
        CASES.two("dot", Tensor::dot);
        CASES.two("outer", Tensor::outer);
        CASES.two("int64_outer", Tensor::outer);
        CASES.one("trace", Tensor::trace);
        CASES.one("trace_wide", Tensor::trace);
        Map<String, String> equations = Map.ofEntries(
            Map.entry("einsum_matmul", "ij,jk->ik"), Map.entry("einsum_batch", "bij,bjk->bik"),
            Map.entry("einsum_attention", "bhqd,bhkd->bhqk"), Map.entry("einsum_transpose", "ij->ji"),
            Map.entry("einsum_sum_all", "ij->"), Map.entry("einsum_sum_rows", "ij->i"),
            Map.entry("einsum_dot", "i,i->"), Map.entry("einsum_outer", "i,j->ij"), Map.entry("einsum_trace", "ii->"),
            Map.entry("einsum_diagonal", "ii->i"), Map.entry("einsum_batch_diagonal", "bii->bi"),
            Map.entry("einsum_implicit", "ij,jk"), Map.entry("einsum_implicit_order", "ba"),
            Map.entry("einsum_ellipsis", "...ij,...jk->...ik"), Map.entry("einsum_ellipsis_broadcast", "...ij,jk->...ik"),
            Map.entry("einsum_three", "ij,jk,kl->il"), Map.entry("einsum_bilinear", "bn,anm,bm->ba"),
            Map.entry("einsum_sum_one_side", "ij,k->ik"), Map.entry("einsum_size_one", "ij,ij->ij"),
            Map.entry("einsum_spaces", "i j , j k -> i k"));
        equations.forEach((name, eq) -> CASES.list(name, in -> Torch.einsum(eq, in.toArray(new Tensor[0]))));
    }

    @TestFactory
    List<DynamicTest> everyCaseGivesWhatPyTorchGives() {
        return Fixtures.tests("tensor/products.json", CASES);
    }
}
