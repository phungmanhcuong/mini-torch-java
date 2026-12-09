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


def shape():
    """Moving, repeating, picking and placing numbers."""
    r = Recorder(300)
    r.both("view", lambda a: a.view(3, 4), [randn(2, 6)])
    r.both("expand", lambda a: a.expand(2, 3, 4), [randn(3, 1)])
    r.both("expand_keep", lambda a: a.expand(-1, 4), [randn(3, 1)])
    r.both("expand_as", lambda a, b: a.expand_as(b), [randn(1, 3), randn(2, 3)])
    r.both("broadcast_to", lambda a: torch.broadcast_to(a, (2, 2, 3)), [randn(3)])
    r.both("repeat", lambda a: a.repeat(2, 3), [randn(2, 2)])
    r.both("repeat_more_axes", lambda a: a.repeat(2, 1, 2), [randn(3)])
    r.both("tile", lambda a: torch.tile(a, (2,)), [randn(2, 3)])
    r.both("repeat_interleave", lambda a: a.repeat_interleave(2, dim=1), [randn(2, 3)])
    r.both("flatten_range", lambda a: a.flatten(1, 2), [randn(2, 3, 4, 2)])
    r.both("flatten_negative", lambda a: a.flatten(-3, -2), [randn(2, 3, 4, 2)])
    r.both("unflatten", lambda a: a.unflatten(1, (2, -1)), [randn(3, 6)])
    r.both("movedim", lambda a: a.movedim(0, 2), [randn(2, 3, 4)])
    r.both("movedim_back", lambda a: a.movedim(-1, 0), [randn(2, 3, 4)])
    r.both("swapaxes", lambda a: a.swapaxes(0, 2), [randn(2, 3, 4)])
    r.both("flip", lambda a: a.flip(0, 2), [randn(2, 3, 2)])
    r.both("roll", lambda a: a.roll(1, 1), [randn(2, 4)])
    r.both("roll_negative_two_axes", lambda a: a.roll((-1, 5), (0, 1)), [randn(3, 4)])
    r.both("roll_flat", lambda a: a.roll(2), [randn(2, 3)])
    r.both("slice_step", lambda a: a[:, 1::2], [randn(2, 7)])
    r.both("slice_negative", lambda a: a[-3:-1], [randn(5, 2)])
    r.both("slice_beyond", lambda a: a[:, 2:100:3], [randn(2, 9)])
    r.both("slice_empty", lambda a: a[:, 4:2], [randn(2, 5)])
    r.both("narrow", lambda a: a.narrow(1, 1, 2), [randn(2, 4)])
    r.both("narrow_negative", lambda a: a.narrow(0, -2, 2), [randn(4, 2)])
    r.both("select", lambda a: a[1], [randn(3, 4)])
    r.both("select_negative_axis", lambda a: a.select(-1, -1), [randn(2, 3, 4)])
    r.both("split", lambda a: a.split(2, 1), [randn(2, 5)])
    r.both("split_sizes", lambda a: a.split([1, 3, 1], 0), [randn(5, 2)])
    r.both("chunk", lambda a: a.chunk(3, 1), [randn(2, 7)])
    r.both("chunk_fewer", lambda a: a.chunk(5, 0), [randn(6)])
    r.both("unbind", lambda a: a.unbind(1), [randn(2, 3)])
    r.both("index_select_tensor", lambda a, i: a.index_select(0, i), [randn(4, 3), torch.tensor([3, 0, 3])])
    r.both("gather", lambda a, i: a.gather(1, i), [randn(3, 4), torch.tensor([[0, 0], [3, 1], [2, 2]])])
    r.both("gather_dim0", lambda a, i: torch.gather(a, 0, i), [randn(3, 2), torch.tensor([[2, 0], [1, 1], [0, 2], [2, 2]])])
    r.both("gather_smaller", lambda a, i: a.gather(0, i), [randn(3, 4, 2), torch.tensor([[[1], [2]]])])
    r.both("scatter", lambda a, i, b: a.scatter(1, i, b),
           [randn(3, 5), torch.tensor([[0, 4], [1, 2], [3, 0]]), randn(3, 2)])
    r.both("scatter_add", lambda a, i, b: a.scatter_add(0, i, b),
           [randn(3, 2), torch.tensor([[0, 1], [0, 1], [2, 0], [0, 0]]), randn(4, 2)])
    r.both("scatter_value", lambda a, i: a.scatter(0, i, 2.5), [randn(3, 2), torch.tensor([[2, 0]])])
    r.one("int64_scatter_add", lambda a, i, b: a.scatter_add(1, i, b), [ints(2, 3), torch.tensor([[0, 0], [2, 1]]), ints(2, 2)])
    r.both("masked_select", lambda a, m: a.masked_select(m), [randn(2, 3), bools(2, 3)])
    r.both("masked_select_broadcast", lambda a, m: a[m.expand(2, 3)], [randn(2, 3), bools(3)])
    r.both("nonzero", lambda a: a.nonzero(), [torch.tensor([[0.0, 1.5, 0.0], [2.0, 0.0, -1.0]], dtype=F64)])
    r.one("bool_nonzero", lambda a: a.nonzero(), [bools(2, 2, 2)])
    r.both("tril", lambda a: a.tril(), [randn(3, 4)])
    r.both("tril_k", lambda a: a.tril(1), [randn(2, 3, 3)])
    r.both("triu", lambda a: a.triu(), [randn(4, 3)])
    r.both("triu_k", lambda a: a.triu(-1), [randn(3, 4)])
    r.one("bool_tril", lambda a: a.tril(), [bools(3, 3)])
    r.both("diagonal", lambda a: a.diagonal(), [randn(3, 4)])
    r.both("diagonal_offset", lambda a: a.diagonal(1, 0, 2), [randn(3, 2, 4)])
    r.both("diagonal_below", lambda a: a.diagonal(-1, -2, -1), [randn(2, 3, 3)])
    r.both("diag_make", lambda a: torch.diag(a), [randn(3)])
    r.both("diag_make_above", lambda a: torch.diag(a, 1), [randn(3)])
    r.both("diag_make_below", lambda a: torch.diag(a, -2), [randn(2)])
    r.both("diag_take", lambda a: torch.diag(a, -1), [randn(3, 3)])
    r.write("tensor/shape.json")


def reductions():
    """Reductions over several axes, running sums and products, places, sorting."""
    r = Recorder(400)
    r.both("sum_dims", lambda a: a.sum((0, 2)), [randn(2, 3, 4)])
    r.both("sum_dims_keep", lambda a: a.sum((-1, 0), keepdim=True), [randn(2, 3, 4)])
    r.one("int64_sum_dims", lambda a: a.sum((0, 1)), [ints(2, 3)])
    r.both("mean_dims", lambda a: a.mean((1, 2)), [randn(2, 3, 4)])
    r.both("var_all", lambda a: a.var(), [randn(3, 4)])
    r.both("var_dim", lambda a: a.var(1), [randn(3, 4)])
    r.both("var_dims_population", lambda a: a.var((0, 2), correction=0, keepdim=True), [randn(2, 3, 4)])
    r.both("std_all", lambda a: a.std(), [randn(3, 4)])
    r.both("std_dim", lambda a: a.std(0), [randn(3, 4)])
    r.both("std_correction_2", lambda a: a.std((1,), correction=2), [randn(2, 5)])
    r.both("prod_all", lambda a: a.prod(), [randn(2, 3)])
    r.both("prod_dim", lambda a: a.prod(1), [randn(2, 3)])
    r.both("prod_dim_keep", lambda a: a.prod(0, keepdim=True), [randn(3, 2)])
    r.both("prod_one_zero", lambda a: a.prod(1), [torch.tensor([[1.5, 0.0, 2.0], [0.0, 0.0, 3.0]], dtype=F64)])
    r.one("int64_prod", lambda a: a.prod(), [ints(4, low=1, high=4)])
    r.one("bool_prod", lambda a: a.prod(0), [bools(3, 2)])
    r.both("logsumexp", lambda a: a.logsumexp(1), [randn(2, 3) * 10])
    r.both("logsumexp_dims_keep", lambda a: a.logsumexp((0, 1), keepdim=True), [randn(2, 3, 2)])
    r.both("logsumexp_minus_inf", lambda a: a.logsumexp(1),
           [torch.tensor([[float("-inf"), float("-inf")], [0.0, float("-inf")]], dtype=F64)], nudge=False)
    r.one("int64_logsumexp", lambda a: a.logsumexp(0), [ints(3)])
    r.both("norm", lambda a: torch.linalg.vector_norm(a), [randn(2, 3)])
    r.both("norm_1_dim", lambda a: torch.linalg.vector_norm(a, 1, dim=1), [off_zero(2, 3)])
    r.both("norm_3_keep", lambda a: torch.linalg.vector_norm(a, 3, dim=(0,), keepdim=True), [off_zero(2, 3)])
    r.both("norm_inf", lambda a: torch.linalg.vector_norm(a, float("inf"), dim=1), [randn(2, 3)])
    r.both("norm_minus_inf", lambda a: torch.linalg.vector_norm(a, float("-inf"), dim=1), [randn(2, 3)])
    r.both("norm_0", lambda a: torch.linalg.vector_norm(a, 0, dim=1),
           [torch.tensor([[0.0, 1.5, 2.0], [0.0, 0.0, 0.0]], dtype=F64)])
    r.both("norm_zero_row", lambda a: torch.linalg.vector_norm(a, dim=1),
           [torch.tensor([[0.0, 0.0], [3.0, 4.0]], dtype=F64)], nudge=False)
    r.one("all", lambda a: a.all(), [bools(2, 3)])
    r.one("all_dim", lambda a: a.all(1), [torch.tensor([[True, True], [True, False]])])
    r.one("any_dim_keep", lambda a: a.any(0, keepdim=True), [torch.tensor([[False, True], [False, False]])])
    r.one("any_numbers", lambda a: a.any(), [torch.tensor([0.0, 0.0, 2.5])])
    r.one("all_int64", lambda a: a.all(0), [torch.tensor([[1, 0], [2, 3]])])
    r.both("count_nonzero", lambda a: torch.count_nonzero(a, dim=1), [torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=F64)])
    r.both("amax", lambda a: a.amax(1), [randn(2, 3)])
    r.both("amax_ties", lambda a: a.amax((0, 1)), [torch.tensor([[1.0, 3.0], [3.0, 2.0]], dtype=F64)], nudge=False)
    r.both("amin_keep", lambda a: a.amin(0, keepdim=True), [randn(3, 2)])
    r.both("min_all", lambda a: a.min(), [randn(2, 3)])
    r.both("min_all_ties", lambda a: a.min(), [torch.tensor([1.0, -1.0, -1.0], dtype=F64)], nudge=False)
    r.one("int64_min_all", lambda a: a.min(), [ints(2, 3)])
    r.both("max_dim_indices", lambda a: tuple(a.max(1)), [randn(3, 4)])
    r.both("max_dim_keep_indices", lambda a: tuple(a.max(0, keepdim=True)), [randn(3, 4)])
    r.both("min_dim_indices", lambda a: tuple(a.min(-1)), [randn(2, 3, 4)])
    r.both("min_dim_values", lambda a: a.min(1).values, [randn(3, 4)])
    r.both("max_dim_nan", lambda a: tuple(a.max(1)), [torch.tensor([[1.0, float("nan"), 3.0], [2.0, 1.0, 0.0]], dtype=F64)], nudge=False)
    r.one("int64_max_dim", lambda a: tuple(a.max(0)), [ints(3, 2)])
    r.both("argmax_keep", lambda a: a.argmax(1, keepdim=True), [randn(3, 4)])
    r.both("argmin_dim", lambda a: a.argmin(0), [randn(3, 4)])
    r.both("cumsum", lambda a: a.cumsum(1), [randn(2, 4)])
    r.both("cumsum_dim0", lambda a: a.cumsum(0), [randn(3, 2)])
    r.one("bool_cumsum", lambda a: a.cumsum(0), [bools(5)])
    r.one("int64_cumsum", lambda a: a.cumsum(-1), [ints(2, 3)])
    r.both("cumprod", lambda a: a.cumprod(1), [randn(2, 4)])
    r.both("cumprod_zero", lambda a: a.cumprod(0), [torch.tensor([2.0, 0.0, 3.0, 0.5], dtype=F64)])
    r.both("sort", lambda a: tuple(a.sort(1)), [randn(3, 4)])
    r.both("sort_descending_dim0", lambda a: tuple(a.sort(0, descending=True)), [randn(3, 4)])
    r.both("sort_nan", lambda a: tuple(a.sort()), [torch.tensor([2.0, float("nan"), -1.0, float("inf")], dtype=F64)], nudge=False)
    r.both("sort_nan_descending", lambda a: tuple(a.sort(descending=True)), [torch.tensor([2.0, float("nan"), -1.0], dtype=F64)], nudge=False)
    r.one("int64_sort", lambda a: tuple(a.sort(stable=True)), [torch.tensor([3, 1, 2, 1, 0])])
    r.both("argsort", lambda a: a.argsort(1, descending=True), [randn(2, 5)])
    r.both("topk", lambda a: tuple(a.topk(2)), [randn(3, 5)])
    r.both("topk_smallest_dim0", lambda a: tuple(a.topk(2, dim=0, largest=False)), [randn(4, 3)])
    r.one("int64_topk", lambda a: tuple(a.topk(3)), [torch.tensor([5, -1, 7, 3, 0])])
    r.write("tensor/reductions.json")


def creation():
    """Making tensors: of a kind, counted, spaced, the identity table, alike, and a copy."""
    r = Recorder(500)
    r.one("zeros_int64", lambda: torch.zeros(2, 3, dtype=torch.int64), [])
    r.one("ones_bool", lambda: torch.ones(2, dtype=torch.bool), [])
    r.one("full_float64", lambda: torch.full((2, 2), 2.5, dtype=F64), [])
    r.one("full_int64_cut", lambda: torch.full((3,), 7, dtype=torch.int64), [])
    r.one("arange_float", lambda: torch.arange(0.0, 1.0, 0.1), [])
    r.one("arange_negative_step", lambda: torch.arange(5.0, -1.0, -1.5), [])
    r.one("arange_int64", lambda: torch.arange(2, 11, 3), [])
    r.one("arange_float64", lambda: torch.arange(-1.0, 1.0, 0.25, dtype=F64), [])
    r.one("linspace", lambda: torch.linspace(-1.0, 2.0, 7), [])
    r.one("linspace_float64", lambda: torch.linspace(0.0, 1.0, 11, dtype=F64), [])
    r.one("linspace_one", lambda: torch.linspace(3.0, 5.0, 1), [])
    r.one("linspace_none", lambda: torch.linspace(3.0, 5.0, 0), [])
    r.one("logspace", lambda: torch.logspace(-2.0, 2.0, 5, base=10.0), [])
    r.one("logspace_base2", lambda: torch.logspace(0.0, 3.0, 4, base=2.0), [])
    r.one("eye", lambda: torch.eye(3), [])
    r.one("eye_wide", lambda: torch.eye(2, 4), [])
    r.one("eye_int64", lambda: torch.eye(3, 2, dtype=torch.int64), [])
    r.both("zeros_like", torch.zeros_like, [randn(2, 3)])
    r.one("ones_like_int64", torch.ones_like, [ints(2, 2)])
    r.both("full_like", lambda a: torch.full_like(a, -3.5), [randn(3)])
    r.one("full_like_bool", lambda a: torch.full_like(a, 2.0), [bools(2)])
    r.both("clone", lambda a: a.clone() * 2.0, [randn(2, 3)])
    r.one("int64_clone", lambda a: a.clone(), [ints(4)])
    r.write("tensor/creation.json")


def products():
    """The strict matrix products and Einstein sums."""
    r = Recorder(600)
    r.both("mm", torch.mm, [randn(3, 4), randn(4, 2)])
    r.both("bmm", torch.bmm, [randn(2, 3, 4), randn(2, 4, 5)])
    r.both("mv", torch.mv, [randn(3, 4), randn(4)])
    r.both("dot", torch.dot, [randn(5), randn(5)])
    r.both("outer", torch.outer, [randn(3), randn(4)])
    r.one("int64_outer", torch.outer, [ints(3), ints(2)])
    r.both("trace", torch.trace, [randn(3, 3)])
    r.both("trace_wide", torch.trace, [randn(2, 4)])
    equations = [
        ("einsum_matmul", "ij,jk->ik", [(3, 4), (4, 2)]),
        ("einsum_batch", "bij,bjk->bik", [(2, 3, 4), (2, 4, 5)]),
        ("einsum_attention", "bhqd,bhkd->bhqk", [(2, 2, 3, 4), (2, 2, 5, 4)]),
        ("einsum_transpose", "ij->ji", [(2, 3)]),
        ("einsum_sum_all", "ij->", [(2, 3)]),
        ("einsum_sum_rows", "ij->i", [(2, 3)]),
        ("einsum_dot", "i,i->", [(4,), (4,)]),
        ("einsum_outer", "i,j->ij", [(3,), (2,)]),
        ("einsum_trace", "ii->", [(3, 3)]),
        ("einsum_diagonal", "ii->i", [(3, 3)]),
        ("einsum_batch_diagonal", "bii->bi", [(2, 3, 3)]),
        ("einsum_implicit", "ij,jk", [(3, 4), (4, 2)]),
        ("einsum_implicit_order", "ba", [(2, 3)]),
        ("einsum_ellipsis", "...ij,...jk->...ik", [(2, 3, 4), (2, 4, 5)]),
        ("einsum_ellipsis_broadcast", "...ij,jk->...ik", [(2, 2, 3, 4), (4, 2)]),
        ("einsum_three", "ij,jk,kl->il", [(2, 3), (3, 4), (4, 2)]),
        ("einsum_bilinear", "bn,anm,bm->ba", [(2, 3), (4, 3, 5), (2, 5)]),
        ("einsum_sum_one_side", "ij,k->ik", [(2, 3), (4,)]),
        ("einsum_size_one", "ij,ij->ij", [(1, 3), (2, 3)]),
        ("einsum_spaces", "i j , j k -> i k", [(2, 3), (3, 2)]),
    ]
    for name, eq, shapes in equations:
        r.both(name, lambda *xs, eq=eq: torch.einsum(eq, *xs), [randn(*s) for s in shapes])
    r.write("tensor/products.json")


def inplace():
    """In-place operations on a clone or a buffer, as PyTorch allows them; the gradient flows through each."""
    r = Recorder(700)

    def on_clone(*steps):
        def fn(a, *rest):
            y = a.clone()
            for step in steps:
                step(y, *rest)
            return y
        return fn

    r.both("add_", on_clone(lambda y, b: y.add_(b)), [randn(2, 3), randn(3)])
    r.both("add_number", on_clone(lambda y: y.add_(1.5)), [randn(2, 3)])
    r.both("sub_", on_clone(lambda y, b: y.sub_(b)), [randn(2, 3), randn(2, 1)])
    r.both("mul_", on_clone(lambda y, b: y.mul_(b)), [randn(2, 3), randn(2, 3)])
    r.both("mul_number", on_clone(lambda y: y.mul_(-2.0)), [randn(2, 3)])
    r.both("div_", on_clone(lambda y, b: y.div_(b)), [randn(2, 3), positive(3)])
    r.both("div_number", on_clone(lambda y: y.div_(4.0)), [randn(3)])
    r.both("pow_", on_clone(lambda y: y.pow_(3.0)), [randn(2, 3)])
    r.both("neg_", on_clone(lambda y: y.neg_()), [randn(3)])
    r.both("abs_", on_clone(lambda y: y.abs_()), [off_zero(3)])
    r.both("exp_", on_clone(lambda y: y.exp_()), [randn(3)])
    r.both("log_", on_clone(lambda y: y.log_()), [positive(3)])
    r.both("sqrt_", on_clone(lambda y: y.sqrt_()), [positive(3)])
    r.both("relu_", on_clone(lambda y: y.relu_()), [off_zero(2, 3)])
    r.both("sigmoid_", on_clone(lambda y: y.sigmoid_()), [randn(3)])
    r.both("tanh_", on_clone(lambda y: y.tanh_()), [randn(3)])
    r.both("clamp_", on_clone(lambda y: y.clamp_(-0.5, 0.5)), [randn(2, 4)])
    r.both("masked_fill_", on_clone(lambda y, m: y.masked_fill_(m, 0.25)), [randn(2, 3), bools(3)])
    r.both("chain", on_clone(lambda y, b: y.mul_(2.0), lambda y, b: y.add_(b), lambda y, b: y.mul_(b),
                             lambda y, b: y.exp_()), [randn(2, 3), randn(2, 3)])
    r.both("fill_", lambda a: on_clone(lambda y: y.fill_(2.0))(a) * a, [randn(3)])
    r.both("zero_", lambda a: on_clone(lambda y: y.zero_())(a) + a, [randn(3)])

    def buffer(a, b):
        buf = torch.zeros(2, 3, dtype=a.dtype)
        buf.add_(a)
        buf.mul_(b)
        buf.add_(a * 2.0)
        return buf
    r.both("buffer", buffer, [randn(2, 3), randn(3)])

    def copy_into(a):
        y = torch.zeros(2, 3, dtype=a.dtype)
        y.copy_(a)
        return y * 3.0
    r.both("copy_", copy_into, [randn(3)])
    r.one("copy_float64_into_float32", lambda a: torch.zeros(3).copy_(a), [randn(3)], nudge=False)
    r.one("copy_float_into_int64", lambda a: torch.zeros(3, dtype=torch.int64).copy_(a.detach()), [randn(3) * 4])

    def whole(a):
        y = a.clone()
        y.add_(3)
        y.mul_(2)
        y.clamp_(-4, 8)
        return y
    r.one("int64_steps", whole, [ints(2, 3)])
    r.one("float32_add_float64", lambda a, b: on_clone(lambda y, c: y.add_(c))(a, b), [randn(3).float(), randn(3)])
    r.write("tensor/inplace.json")


def assign():
    """Python's x[...] = v, written as PyTorch's functions."""
    r = Recorder(800)
    r.both("slice_scatter", lambda a, b: torch.slice_scatter(a, b, 1, 1, 5, 2), [randn(3, 6), randn(3, 2)])
    r.both("slice_scatter_dim0", lambda a, b: torch.slice_scatter(a, b, 0, -2), [randn(4, 3), randn(2, 3)])
    r.both("select_scatter", lambda a, b: torch.select_scatter(a, b, 1, -1), [randn(2, 3, 2), randn(2, 2)])
    r.both("index_copy", lambda a, b: a.index_copy(0, torch.tensor([2, 0]), b), [randn(4, 3), randn(2, 3)])
    r.both("index_add", lambda a, b: a.index_add(1, torch.tensor([1, 1, 0]), b), [randn(2, 3), randn(2, 3)])
    r.both("index_fill", lambda a: a.index_fill(1, torch.tensor([0, 2]), -1.5), [randn(2, 4)])
    r.one("int64_index_fill", lambda a: a.index_fill(0, torch.tensor([1]), 7), [ints(3, 2)])

    def assigned(a, b):
        y = a.clone()
        y[:, 1:3] = b
        return y
    r.both("python_assignment", assigned, [randn(2, 4), randn(2, 2)])

    def inplace_index(a, b):
        y = a.clone()
        y.index_copy_(1, torch.tensor([3, 0]), b)
        y.index_add_(0, torch.tensor([1, 1]), torch.ones(2, 4, dtype=a.dtype) * 0.5)
        y.index_fill_(1, torch.tensor([2]), 9.0)
        return y
    r.both("index_inplace", inplace_index, [randn(3, 4), randn(3, 2)])
    r.write("tensor/assign.json")


if __name__ == "__main__":
    dtypes()
    math()
    shape()
    reductions()
    creation()
    products()
    inplace()
    assign()
