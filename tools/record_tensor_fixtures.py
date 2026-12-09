"""Tensor operations and autograd in real PyTorch, for the Java tests: writes src/test/resources/fixtures/tensor/*.json.
   python3 tools/record_tensor_fixtures.py            (needs torch; the files are in the repo, so the tests do not)

Each file has its own seed: adding a case at the end of one file leaves every other number as it is."""
import torch
import torch.nn.functional as F

from fixtures.recorder import Recorder, bools, ints, off_zero, positive, randn

F64 = torch.float64


def dtypes():
    """Every operation the library had before number types, on 64-bit and 32-bit floats; then mixed kinds."""
    r = Recorder(100)
    r.both("add", lambda a, b: a + b, [randn(2, 3), randn(2, 3)])
    r.both("add_broadcast", lambda a, b: a + b, [randn(2, 1, 3), randn(4, 1)])
    r.both("sub_broadcast", lambda a, b: a - b, [randn(3, 1), randn(1, 4)])
    r.both("mul_broadcast", lambda a, b: a * b, [randn(2, 3, 4), randn(3, 1)])
    r.both("div_broadcast", lambda a, b: a / b, [randn(2, 3), positive(3)])
    r.both("add_number", lambda a: a + 1.5, [randn(2, 3)])
    r.both("sub_number", lambda a: a - 0.25, [randn(2, 3)])
    r.both("mul_number", lambda a: a * -2.5, [randn(2, 3)])
    r.both("div_number", lambda a: a / 4.0, [randn(2, 3)])
    r.both("add_whole_number", lambda a: a + 2, [randn(2, 3)])
    r.both("neg", lambda a: -a, [randn(2, 3)])
    r.both("pow_3", lambda a: a ** 3, [randn(2, 3)])
    r.both("pow_half", lambda a: a ** 0.5, [positive(2, 3)])
    r.both("pow_0", lambda a: a ** 0.0, [randn(2, 3)])
    r.both("exp", torch.exp, [randn(2, 3)])
    r.both("log", torch.log, [positive(2, 3)])
    r.both("sqrt", torch.sqrt, [positive(2, 3)])
    r.both("abs", torch.abs, [off_zero(2, 3)])
    r.both("relu", torch.relu, [off_zero(3, 4)])
    r.both("tanh", torch.tanh, [randn(2, 3)])
    r.both("sigmoid", torch.sigmoid, [randn(2, 3)])
    r.both("silu", F.silu, [randn(2, 3)])
    r.both("matmul_2d", lambda a, b: a @ b, [randn(3, 4), randn(4, 2)])
    r.both("matmul_batch_right_2d", lambda a, b: a @ b, [randn(2, 3, 4), randn(4, 2)])
    r.both("matmul_broadcast_batch", lambda a, b: a @ b, [randn(2, 1, 3, 4), randn(3, 4, 2)])
    r.both("matmul_1d_2d", lambda a, b: a @ b, [randn(4), randn(4, 2)])
    r.both("matmul_2d_1d", lambda a, b: a @ b, [randn(3, 4), randn(4)])
    r.both("matmul_1d_1d", lambda a, b: a @ b, [randn(4), randn(4)])
    r.both("matmul_same_twice", lambda a: a @ a, [randn(3, 3)])
    r.both("reshape", lambda a: a.reshape(3, 4), [randn(2, 6)])
    r.both("flatten_1", lambda a: a.flatten(1), [randn(2, 3, 2)])
    r.both("unsqueeze_1", lambda a: a.unsqueeze(1), [randn(2, 3)])
    r.both("squeeze", lambda a: a.squeeze(1), [randn(2, 1, 3)])
    r.both("transpose", lambda a: a.transpose(0, 1), [randn(2, 3)])
    r.both("permute", lambda a: a.permute(2, 0, 1), [randn(2, 3, 4)])
    r.both("slice", lambda a: a[:, 1:3], [randn(3, 4)])
    r.both("index_select", lambda a: a.index_select(1, torch.tensor([2, 2, 0])), [randn(2, 3, 2)])
    r.both("index_select_one_number", lambda a: a.index_select(0, torch.tensor([0])), [randn(())])
    r.both("cat", lambda a, b: torch.cat([a, b], 1), [randn(2, 3), randn(2, 2)])
    r.both("stack", lambda a, b: torch.stack([a, b], 1), [randn(2, 3), randn(2, 3)])
    r.both("sum_all", lambda a: a.sum(), [randn(2, 3)])
    r.both("sum_dim", lambda a: a.sum(1), [randn(2, 3, 2)])
    r.both("sum_dim_keep", lambda a: a.sum(0, keepdim=True), [randn(2, 3)])
    r.both("mean_all", lambda a: a.mean(), [randn(2, 3)])
    r.both("mean_dim", lambda a: a.mean(-1), [randn(2, 3)])
    r.both("max_all", lambda a: a.max(), [randn(2, 3)])
    r.both("max_all_ties", lambda a: a.max(), [torch.tensor([1.0, 3.0, 3.0, 2.0], dtype=F64)], nudge=False)
    r.both("max_dim", lambda a: a.max(1).values, [randn(2, 3, 2)])
    r.both("max_dim_keep", lambda a: a.max(0, keepdim=True).values, [randn(2, 3)])
    r.both("softmax", lambda a: a.softmax(-1), [randn(2, 5)])
    r.both("softmax_mid", lambda a: a.softmax(1), [randn(2, 3, 2)])
    r.both("log_softmax", lambda a: a.log_softmax(-1), [randn(2, 5)])
    r.both("log_softmax_mid", lambda a: a.log_softmax(1), [randn(2, 3, 2)])
    r.both("chain", lambda a, b, c: ((a @ b).tanh() * c + a.sum(1, keepdim=True)).exp().mean(0),
           [randn(3, 4), randn(4, 2), randn(2)])
    # one kind into another
    r.both("to_float64", lambda a: a.to(torch.float64) * 3, [randn(2, 3)])
    r.both("to_float32", lambda a: a.to(torch.float32) * 3, [randn(2, 3)], nudge=False)  # 32 bits: too rough
    r.both("to_int64", lambda a: a.to(torch.int64), [randn(2, 3) * 4])
    r.both("to_bool", lambda a: a.to(torch.bool), [torch.tensor([0.0, -0.0, 0.5, -3.0], dtype=F64)])
    r.one("int64_to_float32", lambda a: a.to(torch.float32), [ints(2, 3)])
    r.one("bool_to_int64", lambda a: a.to(torch.int64), [bools(2, 3)])
    r.one("int64_to_bool", lambda a: a.to(torch.bool), [ints(2, 3, low=-1, high=2)])
    # two kinds in one operation: the bigger kind wins
    f32 = lambda *shape: randn(*shape).float()
    r.one("add_int64_float32", lambda a, b: a + b, [ints(2, 3), f32(2, 3)])
    r.one("add_float32_float64", lambda a, b: a + b, [f32(2, 3), randn(3)])
    r.one("sub_float64_float32", lambda a, b: a - b, [randn(2, 3), f32(2, 3)])
    r.one("mul_int64_float64", lambda a, b: a * b, [ints(2, 3), randn(2, 3)])
    r.one("div_float32_int64", lambda a, b: a / b, [f32(2, 3), ints(3, low=1)])
    r.one("add_bool_float32", lambda a, b: a + b, [bools(2, 3), f32(2, 3)])
    r.one("add_int64_int64", lambda a, b: a + b, [ints(2, 3), ints(3)])
    r.one("sub_int64_int64", lambda a, b: a - b, [ints(2, 3), ints(3)])
    r.one("mul_int64_int64", lambda a, b: a * b, [ints(2, 3), ints(3)])
    r.one("div_int64_int64", lambda a, b: a / b, [ints(2, 3), ints(3, low=1)])
    r.one("add_bool_int64", lambda a, b: a + b, [bools(2, 3), ints(2, 3)])
    r.one("add_bool_bool", lambda a, b: a + b, [bools(2, 3), bools(2, 3)])
    r.one("mul_bool_bool", lambda a, b: a * b, [bools(2, 3), bools(2, 3)])
    r.one("matmul_float32_to_float64", lambda a, b: a.double() @ b, [f32(2, 3), randn(3, 2)])
    # a tensor of whole numbers or true/false and a plain number
    r.one("int64_add_whole", lambda a: a + 2, [ints(2, 3)])
    r.one("int64_add_fraction", lambda a: a + 2.5, [ints(2, 3)])
    r.one("int64_sub_whole", lambda a: a - 2, [ints(2, 3)])
    r.one("int64_mul_whole", lambda a: a * 3, [ints(2, 3)])
    r.one("int64_mul_fraction", lambda a: a * 0.5, [ints(2, 3)])
    r.one("int64_div_number", lambda a: a / 2, [ints(2, 3)])
    r.one("bool_add_whole", lambda a: a + 1, [bools(2, 3)])
    r.one("bool_mul_fraction", lambda a: a * 2.5, [bools(2, 3)])
    r.one("int64_pow_whole", lambda a: a ** 2, [ints(2, 3)])
    r.one("int64_pow_fraction", lambda a: a ** 2.0, [ints(2, 3)])
    r.one("bool_pow_whole", lambda a: a ** 2, [bools(2, 3)])
    # whole numbers and true/false through the other operations
    r.one("int64_neg", lambda a: -a, [ints(2, 3)])
    r.one("int64_abs", torch.abs, [ints(2, 3)])
    r.one("int64_relu", torch.relu, [ints(2, 3)])
    r.one("int64_exp", torch.exp, [ints(2, 3, low=-2, high=3)])
    r.one("int64_log", torch.log, [ints(2, 3, low=1)])
    r.one("bool_sqrt", torch.sqrt, [bools(2, 3)])
    r.one("int64_tanh", torch.tanh, [ints(2, 3)])
    r.one("bool_sigmoid", torch.sigmoid, [bools(2, 3)])
    r.one("int64_sum", lambda a: a.sum(), [ints(2, 3)])
    r.one("bool_sum", lambda a: a.sum(), [bools(2, 3)])
    r.one("int64_sum_dim", lambda a: a.sum(1), [ints(2, 3)])
    r.one("bool_sum_dim_keep", lambda a: a.sum(0, keepdim=True), [bools(2, 3)])
    r.one("bool_max", lambda a: a.max(), [bools(2, 3)])
    r.one("int64_max", lambda a: a.max(), [ints(2, 3)])
    r.one("int64_max_dim", lambda a: a.max(1).values, [ints(2, 3)])
    r.one("int64_matmul", lambda a, b: a @ b, [ints(2, 3), ints(3, 2)])
    r.one("cat_int64_float32", lambda a, b: torch.cat([a, b]), [ints(3), f32(2)])
    r.one("cat_bool_int64", lambda a, b: torch.cat([a, b]), [bools(3), ints(2)])
    r.one("cat_float32_float64", lambda a, b: torch.cat([a, b], 1), [f32(2, 2), randn(2, 1)])
    r.one("cat_bool_bool", lambda a, b: torch.cat([a, b]), [bools(3), bools(2)])
    r.one("int64_reshape", lambda a: a.reshape(3, 2), [ints(2, 3)])
    r.one("bool_permute", lambda a: a.permute(1, 0), [bools(2, 3)])
    r.one("int64_slice", lambda a: a[:, 1:3], [ints(2, 4)])
    r.one("int64_index_select", lambda a: a.index_select(0, torch.tensor([1, 1, 0])), [ints(2, 3)])
    r.one("argmax_int64", lambda a: a.argmax(1), [ints(3, 4)])
    r.one("argmax_float64", lambda a: a.argmax(1), [randn(3, 4)])
    r.one("argmax_all_float64", lambda a: a.argmax(), [randn(3, 4)])
    r.write("tensor/dtypes.json")


def math():
    """Math number by number, comparisons, choices."""
    r = Recorder(200)
    unit = lambda *shape: torch.rand(*shape, dtype=F64) * 1.6 - 0.8  # inside -1..1, for asin, acos, atanh
    for name, fn, make in [
            ("log2", torch.log2, positive), ("log10", torch.log10, positive), ("log1p", torch.log1p, positive),
            ("expm1", torch.expm1, randn), ("exp2", torch.exp2, randn), ("sin", torch.sin, randn),
            ("cos", torch.cos, randn), ("tan", torch.tan, unit), ("asin", torch.asin, unit),
            ("acos", torch.acos, unit), ("atan", torch.atan, randn), ("sinh", torch.sinh, randn),
            ("cosh", torch.cosh, randn), ("asinh", torch.asinh, randn),
            ("acosh", torch.acosh, lambda *shape: positive(*shape) + 1), ("atanh", torch.atanh, unit),
            ("rsqrt", torch.rsqrt, positive), ("reciprocal", torch.reciprocal, positive),
            ("erf", torch.erf, randn), ("erfc", torch.erfc, randn), ("square", torch.square, randn),
            ("floor", torch.floor, lambda *shape: randn(*shape) * 3), ("ceil", torch.ceil, lambda *shape: randn(*shape) * 3),
            ("round", torch.round, lambda *shape: randn(*shape) * 3), ("trunc", torch.trunc, lambda *shape: randn(*shape) * 3),
            ("frac", torch.frac, lambda *shape: randn(*shape) * 3), ("sign", torch.sign, off_zero)]:
        r.both(name, fn, [make(2, 3)])
    wide = torch.tensor([-6.5, -3.5, -2.5, -1.0, -1e-9, 0.0, 1e-9, 0.5, 2.0, 2.5, 3.0, 3.5, 5.0, 9.0, 27.5], dtype=F64)
    r.both("erf_far", torch.erf, [wide])
    r.both("erfc_far", torch.erfc, [wide])
    r.both("round_half", torch.round, [torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5], dtype=F64)], nudge=False)
    r.both("sign_special", torch.sign, [torch.tensor([0.0, -0.0, float("nan"), float("inf")], dtype=F64)], nudge=False)
    for name, fn in [("sin", torch.sin), ("log2", torch.log2), ("rsqrt", torch.rsqrt), ("reciprocal", torch.reciprocal),
                     ("erf", torch.erf), ("exp2", torch.exp2), ("square", torch.square), ("floor", torch.floor),
                     ("round", torch.round), ("sign", torch.sign)]:
        r.one("int64_" + name, fn, [ints(2, 3, low=1)])
    for name, fn in [("sin", torch.sin), ("square", torch.square), ("sign", torch.sign), ("reciprocal", torch.reciprocal)]:
        r.one("bool_" + name, fn, [bools(2, 3)])
    special = torch.tensor([float("nan"), float("inf"), -float("inf"), 1.5], dtype=F64)
    r.both("nan_to_num", torch.nan_to_num, [special], nudge=False)
    r.both("nan_to_num_given", lambda a: torch.nan_to_num(a, nan=-1.0, posinf=100.0, neginf=-100.0), [special], nudge=False)
    r.one("int64_nan_to_num", torch.nan_to_num, [ints(2, 3)])
    # clamp
    r.both("clamp", lambda a: a.clamp(-0.5, 0.5), [randn(3, 4)])
    r.both("clamp_bounds", lambda a: a.clamp(1.0, 2.0), [torch.tensor([0.0, 1.0, 1.5, 2.0, 3.0], dtype=F64)], nudge=False)
    r.both("clamp_min_above_max", lambda a: a.clamp(2.0, 1.0), [randn(4) * 3], nudge=False)
    r.both("clamp_min", lambda a: a.clamp(min=0.25), [randn(3, 4)])
    r.both("clamp_max", lambda a: a.clamp(max=0.25), [randn(3, 4)])
    r.both("clamp_min_bounds", lambda a: a.clamp(min=1.0), [torch.tensor([0.0, 1.0, 1.5], dtype=F64)], nudge=False)
    r.both("clamp_max_bounds", lambda a: a.clamp(max=1.0), [torch.tensor([0.0, 1.0, 1.5], dtype=F64)], nudge=False)
    r.one("int64_clamp_whole", lambda a: a.clamp(-2, 2), [ints(2, 3)])
    r.one("int64_clamp_fraction", lambda a: a.clamp(-1.5, 2.5), [ints(2, 3)])
    r.one("bool_clamp_whole", lambda a: a.clamp(0, 1), [bools(2, 3)])
    r.one("int64_clamp_min_whole", lambda a: a.clamp(min=0), [ints(2, 3)])
    r.one("int64_clamp_min_fraction", lambda a: a.clamp(min=0.5), [ints(2, 3)])
    r.one("int64_clamp_max_whole", lambda a: a.clamp(max=1), [ints(2, 3)])
    r.one("int64_clamp_max_fraction", lambda a: a.clamp(max=1.5), [ints(2, 3)])
    # two tensors
    r.both("pow_tensor", lambda a, b: a ** b, [positive(2, 3), randn(3)])
    r.both("pow_tensor_at_zero", lambda a, b: a ** b,
           [torch.tensor([0.0, 0.0, 2.0, 3.0], dtype=F64), torch.tensor([0.0, 2.0, 0.0, 1.0], dtype=F64)], nudge=False)
    r.one("int64_pow_int64", lambda a, b: a ** b, [ints(2, 3), ints(3, low=0, high=4)])
    r.one("int64_pow_float32", lambda a, b: a ** b, [ints(2, 3, low=1), randn(3).float()])
    r.both("number_pow", lambda a: 2.5 ** a, [randn(2, 3)])
    r.one("number_pow_int64", lambda a: 2.0 ** a, [ints(2, 3)])
    r.both("maximum", torch.maximum, [randn(2, 3), randn(3)])
    r.both("minimum", torch.minimum, [randn(2, 3), randn(2, 1)])
    ties_a = torch.tensor([1.0, 2.0, 2.0, 3.0], dtype=F64)
    ties_b = torch.tensor([2.0, 2.0, 1.0, 3.0], dtype=F64)
    r.both("maximum_ties", torch.maximum, [ties_a, ties_b], nudge=False)
    r.both("minimum_ties", torch.minimum, [ties_a, ties_b], nudge=False)
    r.both("maximum_nan", torch.maximum, [torch.tensor([float("nan"), 1.0], dtype=F64),
                                          torch.tensor([1.0, float("nan")], dtype=F64)], nudge=False)
    r.one("maximum_int64_float32", torch.maximum, [ints(2, 3), randn(3).float()])
    r.one("minimum_bool_bool", torch.minimum, [bools(2, 3), bools(2, 3)])
    r.both("atan2", torch.atan2, [randn(2, 3), randn(3)])
    r.one("int64_atan2", torch.atan2, [ints(2, 3, low=1), ints(3, low=1)])
    r.both("hypot", torch.hypot, [randn(2, 3), randn(3)])
    r.both("fmod", torch.fmod, [randn(2, 3) * 5, off_zero(3)])
    r.both("remainder", torch.remainder, [randn(2, 3) * 5, off_zero(3)])
    # PyTorch has no derivative for floor_divide and fails in backward(); here the result is cut off from its inputs
    r.both("floor_divide", lambda a, b: torch.floor_divide(a.detach(), b.detach()), [randn(2, 3) * 5, off_zero(3)])
    whole_a = torch.tensor([-7, 7, -7, 7, 6, 0])
    whole_b = torch.tensor([2, 2, -3, -3, 3, 5])
    r.one("int64_fmod", torch.fmod, [whole_a, whole_b])
    r.one("int64_remainder", torch.remainder, [whole_a, whole_b])
    r.one("int64_floor_divide", torch.floor_divide, [whole_a, whole_b])
    r.both("lerp_tensor", torch.lerp, [randn(2, 3), randn(2, 3), torch.rand(3, dtype=F64)])
    r.both("lerp_number", lambda a, b: torch.lerp(a, b, 0.3), [randn(2, 3), randn(3)])
    r.both("lerp_number_beyond", lambda a, b: torch.lerp(a, b, 2.0), [randn(2, 3), randn(2, 3)])
    # comparisons
    near = lambda: (torch.randint(-2, 3, (2, 3)).double(), torch.randint(-2, 3, (3,)).double())
    for name, fn in [("eq", torch.eq), ("ne", torch.ne), ("lt", torch.lt), ("le", torch.le), ("gt", torch.gt),
                     ("ge", torch.ge)]:
        r.both(name, fn, list(near()))
        r.both(name + "_number", lambda a, fn=fn: fn(a, 1.0), [near()[0]])
        r.one(name + "_int64_float32", fn, [ints(2, 3, low=-1, high=2), torch.randint(-1, 2, (3,)).float()])
    r.one("eq_bool_int64", torch.eq, [bools(2, 3), ints(3, low=0, high=2)])
    r.one("eq_nan", torch.eq, [torch.tensor([float("nan"), 1.0]), torch.tensor([float("nan"), 1.0])])
    for name, fn in [("logical_and", torch.logical_and), ("logical_or", torch.logical_or),
                     ("logical_xor", torch.logical_xor)]:
        r.one(name, fn, [bools(2, 3), bools(3)])
        r.one(name + "_numbers", fn, [ints(2, 3, low=-1, high=2), torch.randint(-1, 2, (2, 3)).float()])
    r.one("logical_not", torch.logical_not, [bools(2, 3)])
    r.one("logical_not_int64", torch.logical_not, [ints(2, 3, low=-1, high=2)])
    r.both("isnan", torch.isnan, [special])
    r.both("isinf", torch.isinf, [special])
    r.both("isfinite", torch.isfinite, [special])
    r.one("int64_isfinite", torch.isfinite, [ints(3)])
    close_a = torch.tensor([1.0, 1.0, float("inf"), float("nan"), 0.0, 1e-9], dtype=F64)
    close_b = torch.tensor([1.0 + 1e-6, 1.0 + 1e-4, float("inf"), float("nan"), 1e-9, 0.0], dtype=F64)
    r.both("isclose", torch.isclose, [close_a, close_b])
    r.both("isclose_given", lambda a, b: torch.isclose(a, b, rtol=1e-3, atol=0.0, equal_nan=True), [close_a, close_b])
    # choices
    r.both("where", lambda c, a, b: torch.where(c, a, b), [bools(2, 3), randn(2, 3), randn(2, 3)])
    r.both("where_broadcast", lambda c, a, b: torch.where(c, a, b), [bools(3), randn(2, 1), randn(2, 1, 1)])
    r.both("where_number", lambda c, a: torch.where(c, a, 2.5), [bools(2, 3), randn(2, 3)])
    r.one("where_int64_float32", lambda c, a, b: torch.where(c, a, b), [bools(2, 3), ints(2, 3), randn(3).float()])
    r.one("where_int64_number", lambda c, a: torch.where(c, a, 2.5), [bools(2, 3), ints(2, 3)])
    r.one("where_bool_bool", lambda c, a, b: torch.where(c, a, b), [bools(2, 3), bools(2, 3), bools(2, 3)])
    r.both("where_same_twice", lambda c, a: torch.where(c, a, a * 2), [bools(2, 3), randn(2, 3)])
    r.both("masked_fill", lambda a, m: a.masked_fill(m, -1.5), [randn(2, 3), bools(2, 3)])
    r.both("masked_fill_broadcast", lambda a, m: a.masked_fill(m, float("-inf")), [randn(2, 3), bools(3)], nudge=False)
    r.both("masked_fill_bigger_mask", lambda a, m: a.masked_fill(m, 7.0), [randn(3), bools(2, 3)])
    r.one("int64_masked_fill", lambda a, m: a.masked_fill(m, 2.5), [ints(2, 3), bools(2, 3)])
    r.one("bool_masked_fill", lambda a, m: a.masked_fill(m, 0), [bools(2, 3), bools(2, 3)])
    r.write("tensor/math.json")


if __name__ == "__main__":
    dtypes()
    math()
