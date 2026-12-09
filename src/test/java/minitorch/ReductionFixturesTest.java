package minitorch;

import java.util.List;
import java.util.function.Function;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * Reductions, running sums and products, places and sorting against real PyTorch: fixtures/tensor/reductions.json,
 * written by tools/record_tensor_fixtures.py.
 */
class ReductionFixturesTest {
    private static final Fixtures.Cases CASES = new Fixtures.Cases();
    private static final double INF = Double.POSITIVE_INFINITY;

    private static void pair(String name, Function<Tensor, ValuesIndices> f) {
        CASES.many(name, in -> {
            ValuesIndices found = f.apply(in.get(0));
            return new Tensor[] {found.values(), found.indices()};
        });
    }

    private static int[] dims(int... dims) {
        return dims;
    }

    static {
        CASES.one("sum_dims", a -> a.sum(dims(0, 2), false));
        CASES.one("sum_dims_keep", a -> a.sum(dims(-1, 0), true));
        CASES.one("int64_sum_dims", a -> a.sum(dims(0, 1), false));
        CASES.one("mean_dims", a -> a.mean(dims(1, 2), false));
        CASES.one("var_all", Tensor::var);
        CASES.one("var_dim", a -> a.var(1));
        CASES.one("var_dims_population", a -> a.var(dims(0, 2), 0, true));
        CASES.one("std_all", Tensor::std);
        CASES.one("std_dim", a -> a.std(0));
        CASES.one("std_correction_2", a -> a.std(dims(1), 2, false));
        CASES.one("prod_all", Tensor::prod);
        CASES.one("prod_dim", a -> a.prod(1, false));
        CASES.one("prod_dim_keep", a -> a.prod(0, true));
        CASES.one("prod_one_zero", a -> a.prod(1, false));
        CASES.one("int64_prod", Tensor::prod);
        CASES.one("bool_prod", a -> a.prod(0, false));
        CASES.one("logsumexp", a -> a.logsumexp(1, false));
        CASES.one("logsumexp_dims_keep", a -> a.logsumexp(dims(0, 1), true));
        CASES.one("logsumexp_minus_inf", a -> a.logsumexp(1, false));
        CASES.one("int64_logsumexp", a -> a.logsumexp(0, false));
        CASES.one("norm", Tensor::norm);
        CASES.one("norm_1_dim", a -> a.norm(1, dims(1), false));
        CASES.one("norm_3_keep", a -> a.norm(3, dims(0), true));
        CASES.one("norm_inf", a -> a.norm(INF, dims(1), false));
        CASES.one("norm_minus_inf", a -> a.norm(-INF, dims(1), false));
        CASES.one("norm_0", a -> a.norm(0, dims(1), false));
        CASES.one("norm_zero_row", a -> a.norm(2, dims(1), false));
        CASES.one("all", Tensor::all);
        CASES.one("all_dim", a -> a.all(1, false));
        CASES.one("any_dim_keep", a -> a.any(0, true));
        CASES.one("any_numbers", Tensor::any);
        CASES.one("all_int64", a -> a.all(0, false));
        CASES.one("count_nonzero", a -> a.countNonzero(1));
        CASES.one("amax", a -> a.amax(dims(1), false));
        CASES.one("amax_ties", a -> a.amax(dims(0, 1), false));
        CASES.one("amin_keep", a -> a.amin(dims(0), true));
        CASES.one("min_all", Tensor::min);
        CASES.one("min_all_ties", Tensor::min);
        CASES.one("int64_min_all", Tensor::min);
        pair("max_dim_indices", a -> a.maxWithIndices(1, false));
        pair("max_dim_keep_indices", a -> a.maxWithIndices(0, true));
        pair("min_dim_indices", a -> a.minWithIndices(-1, false));
        CASES.one("min_dim_values", a -> a.min(1));
        pair("max_dim_nan", a -> a.maxWithIndices(1, false));
        pair("int64_max_dim", a -> a.maxWithIndices(0, false));
        CASES.one("argmax_keep", a -> a.argmax(1, true));
        CASES.one("argmin_dim", a -> a.argmin(0, false));
        CASES.one("cumsum", a -> a.cumsum(1));
        CASES.one("cumsum_dim0", a -> a.cumsum(0));
        CASES.one("bool_cumsum", a -> a.cumsum(0));
        CASES.one("int64_cumsum", a -> a.cumsum(-1));
        CASES.one("cumprod", a -> a.cumprod(1));
        CASES.one("cumprod_zero", a -> a.cumprod(0));
        pair("sort", a -> a.sort(1, false));
        pair("sort_descending_dim0", a -> a.sort(0, true));
        pair("sort_nan", Tensor::sort);
        pair("sort_nan_descending", a -> a.sort(-1, true));
        pair("int64_sort", Tensor::sort);
        CASES.one("argsort", a -> a.argsort(1, true));
        pair("topk", a -> a.topk(2));
        pair("topk_smallest_dim0", a -> a.topk(2, 0, false));
        pair("int64_topk", a -> a.topk(3));
    }

    @TestFactory
    List<DynamicTest> everyCaseGivesWhatPyTorchGives() {
        return Fixtures.tests("tensor/reductions.json", CASES);
    }
}
