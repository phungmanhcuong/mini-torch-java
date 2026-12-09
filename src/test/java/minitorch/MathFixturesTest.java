package minitorch;

import java.util.List;
import java.util.Map;
import java.util.function.BinaryOperator;
import java.util.function.Function;

import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.TestFactory;

/**
 * Math number by number, comparisons and choices against real PyTorch: fixtures/tensor/math.json, written by
 * tools/record_tensor_fixtures.py.
 */
class MathFixturesTest {
    private static final Fixtures.Cases CASES = new Fixtures.Cases();

    private static void one(Function<Tensor, Tensor> f, String... names) {
        for (String name : names) {
            CASES.one(name, f);
        }
    }

    private static void two(BinaryOperator<Tensor> f, String... names) {
        for (String name : names) {
            CASES.two(name, f);
        }
    }

    static {
        Map<String, Function<Tensor, Tensor>> plain = Map.ofEntries(
            Map.entry("log2", Tensor::log2), Map.entry("log10", Tensor::log10), Map.entry("log1p", Tensor::log1p),
            Map.entry("expm1", Tensor::expm1), Map.entry("exp2", Tensor::exp2), Map.entry("sin", Tensor::sin),
            Map.entry("cos", Tensor::cos), Map.entry("tan", Tensor::tan), Map.entry("asin", Tensor::asin),
            Map.entry("acos", Tensor::acos), Map.entry("atan", Tensor::atan), Map.entry("sinh", Tensor::sinh),
            Map.entry("cosh", Tensor::cosh), Map.entry("asinh", Tensor::asinh), Map.entry("acosh", Tensor::acosh),
            Map.entry("atanh", Tensor::atanh), Map.entry("rsqrt", Tensor::rsqrt),
            Map.entry("reciprocal", Tensor::reciprocal), Map.entry("erf", Tensor::erf), Map.entry("erfc", Tensor::erfc),
            Map.entry("square", Tensor::square), Map.entry("floor", Tensor::floor), Map.entry("ceil", Tensor::ceil),
            Map.entry("round", Tensor::round), Map.entry("trunc", Tensor::trunc), Map.entry("frac", Tensor::frac),
            Map.entry("sign", Tensor::sign));
        plain.forEach(CASES::one);
        for (String name : List.of("sin", "log2", "rsqrt", "reciprocal", "erf", "exp2", "square", "floor", "round",
                                   "sign")) {
            CASES.one("int64_" + name, plain.get(name));
        }
        for (String name : List.of("sin", "square", "sign", "reciprocal")) {
            CASES.one("bool_" + name, plain.get(name));
        }
        one(Tensor::erf, "erf_far");
        one(Tensor::erfc, "erfc_far");
        one(Tensor::round, "round_half");
        one(Tensor::sign, "sign_special");
        one(Tensor::nanToNum, "nan_to_num", "int64_nan_to_num");
        one(a -> a.nanToNum(-1.0, 100.0, -100.0), "nan_to_num_given");
        one(a -> a.clamp(-0.5, 0.5), "clamp");
        one(a -> a.clamp(1.0, 2.0), "clamp_bounds");
        one(a -> a.clamp(2.0, 1.0), "clamp_min_above_max");
        one(a -> a.clampMin(0.25), "clamp_min");
        one(a -> a.clampMax(0.25), "clamp_max");
        one(a -> a.clampMin(1.0), "clamp_min_bounds");
        one(a -> a.clampMax(1.0), "clamp_max_bounds");
        one(a -> a.clamp(-2, 2), "int64_clamp_whole");
        one(a -> a.clamp(-1.5, 2.5), "int64_clamp_fraction");
        one(a -> a.clamp(0, 1), "bool_clamp_whole");
        one(a -> a.clampMin(0), "int64_clamp_min_whole");
        one(a -> a.clampMin(0.5), "int64_clamp_min_fraction");
        one(a -> a.clampMax(1), "int64_clamp_max_whole");
        one(a -> a.clampMax(1.5), "int64_clamp_max_fraction");
        two(Tensor::pow, "pow_tensor", "pow_tensor_at_zero", "int64_pow_int64", "int64_pow_float32");
        one(a -> Torch.pow(2.5, a), "number_pow");
        one(a -> Torch.pow(2.0, a), "number_pow_int64");
        two(Tensor::maximum, "maximum", "maximum_ties", "maximum_nan", "maximum_int64_float32");
        two(Tensor::minimum, "minimum", "minimum_ties", "minimum_bool_bool");
        two(Tensor::atan2, "atan2", "int64_atan2");
        two(Tensor::hypot, "hypot");
        two(Tensor::fmod, "fmod", "int64_fmod");
        two(Tensor::remainder, "remainder", "int64_remainder");
        two(Tensor::floorDivide, "floor_divide", "int64_floor_divide");
        CASES.list("lerp_tensor", in -> in.get(0).lerp(in.get(1), in.get(2)));
        two((a, b) -> a.lerp(b, 0.3), "lerp_number");
        two((a, b) -> a.lerp(b, 2.0), "lerp_number_beyond");
        two(Tensor::eq, "eq", "eq_int64_float32", "eq_bool_int64", "eq_nan");
        two(Tensor::ne, "ne", "ne_int64_float32");
        two(Tensor::lt, "lt", "lt_int64_float32");
        two(Tensor::le, "le", "le_int64_float32");
        two(Tensor::gt, "gt", "gt_int64_float32");
        two(Tensor::ge, "ge", "ge_int64_float32");
        one(a -> a.eq(1.0), "eq_number");
        one(a -> a.ne(1.0), "ne_number");
        one(a -> a.lt(1.0), "lt_number");
        one(a -> a.le(1.0), "le_number");
        one(a -> a.gt(1.0), "gt_number");
        one(a -> a.ge(1.0), "ge_number");
        two(Tensor::logicalAnd, "logical_and", "logical_and_numbers");
        two(Tensor::logicalOr, "logical_or", "logical_or_numbers");
        two(Tensor::logicalXor, "logical_xor", "logical_xor_numbers");
        one(Tensor::logicalNot, "logical_not", "logical_not_int64");
        one(Tensor::isnan, "isnan");
        one(Tensor::isinf, "isinf");
        one(Tensor::isfinite, "isfinite", "int64_isfinite");
        two(Tensor::isclose, "isclose");
        two((a, b) -> a.isclose(b, 1e-3, 0.0, true), "isclose_given");
        for (String name : List.of("where", "where_broadcast", "where_int64_float32", "where_bool_bool")) {
            CASES.list(name, in -> Torch.where(in.get(0), in.get(1), in.get(2)));
        }
        two((c, a) -> a.where(c, 2.5), "where_number", "where_int64_number");
        two((c, a) -> a.where(c, a.mul(2)), "where_same_twice");
        two((a, m) -> a.maskedFill(m, -1.5), "masked_fill");
        two((a, m) -> a.maskedFill(m, Double.NEGATIVE_INFINITY), "masked_fill_broadcast");
        two((a, m) -> a.maskedFill(m, 7.0), "masked_fill_bigger_mask");
        two((a, m) -> a.maskedFill(m, 2.5), "int64_masked_fill");
        two((a, m) -> a.maskedFill(m, 0), "bool_masked_fill");
    }

    @TestFactory
    List<DynamicTest> everyCaseGivesWhatPyTorchGives() {
        return Fixtures.tests("tensor/math.json", CASES);
    }
}
