"""Runs the torch.nn test cases in real PyTorch and writes what it gives to src/test/resources/nn/*.json. The Java
tests read those files, so they do not need Python.
   python3 tools/record_nn.py            every file
   python3 tools/record_nn.py init       one file

   Each file has its own seed: adding a case to one file leaves the others as they are."""
import json
import pathlib
import sys
import warnings

import torch
from torch import nn

OUT = pathlib.Path(__file__).resolve().parent.parent / "src" / "test" / "resources" / "nn"
torch.set_default_dtype(torch.float32)


def box(t):
    """A tensor as plain JSON: its shape and its numbers, row after row."""
    t = t.detach().to(torch.float32)
    return {"shape": list(t.shape), "data": [float(x) for x in t.reshape(-1)]}


def shaken(layer):
    """The layer with every weight and buffer moved off its tidy start (ones, zeros), so that each one matters."""
    with torch.no_grad():
        for name, value in layer.state_dict().items():
            if name.endswith("num_batches_tracked"):
                continue
            value.add_(torch.randn(value.shape) * 0.3)
            if name.endswith("running_var"):
                value.abs_().add_(0.5)
    return layer


def off(points, gap=0.05):
    """Random numbers that keep away from the given corner points, where a slope jumps, by at least the gap."""
    def make(*shape):
        t = torch.randn(*shape) * 2
        for point in points:
            near = (t - point).abs() < gap
            t = torch.where(near, t + 2 * gap, t)
        return t
    return make


def case(name, layer, inputs, call=None, fixed=(), **more):
    """One case: a layer (or None) with its weights, the inputs, the result, random weights for the result (the
    "loss" is sum(result * weights), so the gradients are not all 1), and the gradient of every input and weight.
    fixed: tensors the call gets after the inputs, without a gradient. more: plain values the Java side needs."""
    leaves = [t.clone().requires_grad_(True) for t in inputs]
    state = {k: box(v) for k, v in layer.state_dict().items()} if layer is not None else {}
    args = leaves + list(fixed)
    out = call(layer, *args) if call else layer(*args)
    weights = torch.randn(out.shape)
    (out * weights).sum().backward()
    recorded = {"name": name, "state": state, "inputs": [box(t) for t in inputs], "fixed": [box(t) for t in fixed],
                "out": box(out), "weights": box(weights),
                "grads": [box(t.grad if t.grad is not None else torch.zeros_like(t)) for t in leaves]}
    if layer is not None:
        recorded["param_grads"] = {k: box(v.grad if v.grad is not None else torch.zeros_like(v))
                                   for k, v in layer.named_parameters()}
        recorded["state_after"] = {k: box(v) for k, v in layer.state_dict().items()}
    recorded.update(more)
    return recorded


def spread(t):
    """What a test can compare of random numbers: how many, their mean, spread, ends, and five cut points."""
    t = t.detach().double().reshape(-1)
    cuts = torch.quantile(t, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.float64))
    return {"count": t.numel(), "mean": float(t.mean()), "std": float(t.std()), "min": float(t.min()),
            "max": float(t.max()), "cuts": [float(c) for c in cuts]}


def init_cases():
    """The spread of the numbers each torch.nn.init function draws, and of each layer's starting weights."""
    torch.manual_seed(0)
    init = nn.init
    c = []
    add = lambda name, t: c.append({"name": name, **spread(t)})
    w = lambda: torch.empty(300, 200)
    add("uniform", init.uniform_(w(), -0.3, 0.7))
    add("normal", init.normal_(w(), 0.5, 2.0))
    add("xavier_uniform", init.xavier_uniform_(w()))
    add("xavier_uniform_gain", init.xavier_uniform_(w(), gain=init.calculate_gain("tanh")))
    add("xavier_normal", init.xavier_normal_(w()))
    add("xavier_normal_conv", init.xavier_normal_(torch.empty(40, 30, 5, 5), gain=2.0))
    add("kaiming_uniform", init.kaiming_uniform_(w()))
    add("kaiming_uniform_fan_out_relu", init.kaiming_uniform_(w(), mode="fan_out", nonlinearity="relu"))
    add("kaiming_uniform_leaky", init.kaiming_uniform_(w(), a=0.2))
    add("kaiming_normal", init.kaiming_normal_(w()))
    add("kaiming_normal_conv_fan_out", init.kaiming_normal_(torch.empty(40, 30, 5, 5), mode="fan_out",
                                                            nonlinearity="relu"))
    add("trunc_normal", init.trunc_normal_(w()))
    add("trunc_normal_shifted", init.trunc_normal_(w(), mean=1.0, std=0.5, a=0.8, b=2.5))
    add("orthogonal_tall", init.orthogonal_(w()))
    add("orthogonal_wide", init.orthogonal_(torch.empty(200, 300), gain=2.0))
    # layers: the weights a new layer starts with
    linear = nn.Linear(200, 300)
    add("linear.weight", linear.weight)
    add("linear.bias", nn.Linear(4, 60000).bias)
    conv = nn.Conv2d(30, 40, 5)
    add("conv2d.weight", conv.weight)
    add("conv2d.bias", nn.Conv2d(3, 60000, 2).bias)
    add("embedding.weight", nn.Embedding(300, 200).weight)
    add("bilinear.weight", nn.Bilinear(40, 30, 50).weight)
    add("bilinear.bias", nn.Bilinear(4, 3, 60000).bias)
    add("conv1d.weight", nn.Conv1d(30, 400, 5).weight)
    add("conv2d_groups.weight", nn.Conv2d(40, 300, 3, groups=4).weight)
    add("conv_transpose2d.weight", nn.ConvTranspose2d(40, 60, 5).weight)
    add("conv_transpose2d.bias", nn.ConvTranspose2d(2, 60000, 3).bias)
    attention = nn.MultiheadAttention(200, 4)
    add("mha.in_proj_weight", attention.in_proj_weight)
    add("mha.out_proj.weight", attention.out_proj.weight)
    add("lstm.weight_ih_l0", nn.LSTM(100, 150).weight_ih_l0)
    add("gru.weight_hh_l0", nn.GRU(10, 150).weight_hh_l0)
    return c


def activation_cases():
    torch.manual_seed(1)
    F = nn.functional
    c = []
    fn = lambda name, f, x: c.append(case(name, None, [x], call=lambda _, t: f(t)))
    layer = lambda name, made, x: c.append(case(name, made, [x]))
    smooth = lambda: torch.randn(3, 4) * 2
    fn("gelu", F.gelu, smooth())
    fn("gelu_tanh", lambda t: F.gelu(t, approximate="tanh"), smooth())
    fn("gelu_far", F.gelu, torch.tensor([-9.0, -6.0, -4.0, 4.0, 6.0, 9.0, 0.0]))
    fn("leaky_relu", F.leaky_relu, off([0])(3, 4))
    fn("leaky_relu_slope", lambda t: F.leaky_relu(t, 0.2), off([0])(3, 4))
    fn("elu", F.elu, off([0])(3, 4))
    fn("elu_alpha", lambda t: F.elu(t, 0.5), off([0])(3, 4))
    fn("softplus", F.softplus, smooth())
    fn("softplus_beta_threshold", lambda t: F.softplus(t, beta=2.0, threshold=3.0), off([1.5])(3, 4))
    fn("softplus_far", F.softplus, torch.tensor([-30.0, -19.0, 19.0, 21.0, 30.0]))
    fn("mish", F.mish, smooth())
    fn("mish_far", F.mish, torch.tensor([-30.0, -10.0, 10.0, 30.0]))
    fn("hardswish", F.hardswish, off([-3, 3])(4, 5))
    # exactly on the corners, where the slope jumps: PyTorch's choice of slope is recorded
    corners = torch.tensor([-3.0, 0.0, 3.0])
    fn("corners_leaky_relu", F.leaky_relu, corners)
    fn("corners_elu_alpha", lambda t: F.elu(t, 0.5), corners)
    fn("corners_hardswish", F.hardswish, corners)
    fn("corners_softplus_threshold", lambda t: F.softplus(t, beta=1.0, threshold=3.0), corners)
    # the layer classes
    layer("layer_gelu", nn.GELU(), smooth())
    layer("layer_gelu_tanh", nn.GELU(approximate="tanh"), smooth())
    layer("layer_leaky_relu", nn.LeakyReLU(0.1), off([0])(3, 4))
    layer("layer_elu", nn.ELU(1.5), off([0])(3, 4))
    layer("layer_softplus", nn.Softplus(0.5, 4.0), off([8])(3, 4))
    layer("layer_mish", nn.Mish(), smooth())
    layer("layer_hardswish", nn.Hardswish(), off([-3, 3])(3, 4))
    layer("layer_softmax", nn.Softmax(dim=1), torch.randn(2, 5, 3))
    layer("layer_log_softmax", nn.LogSoftmax(dim=-1), torch.randn(2, 5))
    return c


def loss_cases():
    torch.manual_seed(2)
    F = nn.functional
    c = []

    def add(name, f, inputs, fixed=(), **more):
        c.append(case(name, None, inputs, call=lambda _, *args: f(*args), fixed=fixed, **more))

    def apart(*shape):
        """Two tensors whose differences keep away from 0 and from 1, the corners of the losses below."""
        a = torch.randn(*shape)
        d = torch.randn(*shape) * 1.5
        for corner in (0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0):
            d = torch.where((d - corner).abs() < 0.05, d + 0.1, d)
        return [a, a - d]

    for reduction in ("mean", "sum", "none"):
        add(f"mse_{reduction}", lambda a, b, r=reduction: F.mse_loss(a, b, reduction=r), [torch.randn(3, 4), torch.randn(3, 4)])
        add(f"l1_{reduction}", lambda a, b, r=reduction: F.l1_loss(a, b, reduction=r), apart(3, 4))
        add(f"smooth_l1_{reduction}", lambda a, b, r=reduction: F.smooth_l1_loss(a, b, reduction=r), apart(3, 4))
        add(f"huber_{reduction}", lambda a, b, r=reduction: F.huber_loss(a, b, reduction=r), apart(3, 4))
    add("smooth_l1_beta", lambda a, b: F.smooth_l1_loss(a, b, beta=0.5), apart(3, 4))
    add("smooth_l1_beta_0", lambda a, b: F.smooth_l1_loss(a, b, beta=0.0), apart(3, 4))
    add("huber_delta", lambda a, b: F.huber_loss(a, b, delta=2.0), apart(3, 4))

    # class numbers
    targets = [1, 0, 4, 4, 2, 3]
    some = [1, -100, 4, -100, 2, 3]
    other = [1, 0, 2, 4, 2, 3]  # with ignore_index=2
    weight = torch.rand(5) + 0.5
    scores = lambda: torch.randn(6, 5)
    # a case with class weights hands them over as a fixed tensor, so the Java side reads them from the file
    with_weight = lambda kw: [kw["weight"]] if "weight" in kw else []
    ce = lambda name, ints, **kw: add(name, lambda x, *w: F.cross_entropy(x, torch.tensor(ints), **kw), [scores()],
                                      fixed=with_weight(kw), ints=ints)
    ce("ce_sum", targets, reduction="sum")
    ce("ce_none", targets, reduction="none")
    ce("ce_none_ignore", some, reduction="none")
    ce("ce_weight", targets, weight=weight)
    ce("ce_weight_ignore", some, weight=weight)
    ce("ce_weight_sum", targets, weight=weight, reduction="sum")
    ce("ce_weight_none", targets, weight=weight, reduction="none")
    ce("ce_smooth", targets, label_smoothing=0.1)
    ce("ce_smooth_ignore", some, label_smoothing=0.2)
    ce("ce_smooth_sum", targets, label_smoothing=0.1, reduction="sum")
    ce("ce_smooth_none_ignore", some, label_smoothing=0.1, reduction="none")
    ce("ce_smooth_weight", targets, label_smoothing=0.1, weight=weight)
    ce("ce_smooth_weight_ignore_2", other, label_smoothing=0.3, weight=weight, ignore_index=2)
    ce("ce_smooth_weight_sum", targets, label_smoothing=0.1, weight=weight, reduction="sum")
    ce("ce_smooth_weight_none_ignore", some, label_smoothing=0.1, weight=weight, reduction="none")
    ce("ce_smooth_1", targets, label_smoothing=1.0)
    probs = torch.softmax(torch.randn(6, 5), 1)
    add("ce_probabilities", lambda x, t: F.cross_entropy(x, t), [scores()], fixed=[probs])
    add("ce_probabilities_weight_smooth_sum", lambda x, t, w: F.cross_entropy(x, t, weight=w, label_smoothing=0.2, reduction="sum"), [scores()], fixed=[probs, weight])
    add("ce_probabilities_none", lambda x, t: F.cross_entropy(x, t, reduction="none"), [scores()], fixed=[probs])
    logp = lambda: torch.log_softmax(torch.randn(6, 5), 1)
    nll = lambda name, ints, **kw: add(name, lambda x, *w: F.nll_loss(x, torch.tensor(ints), **kw), [logp()],
                                       fixed=with_weight(kw), ints=ints)
    nll("nll", targets)
    nll("nll_ignore", some)
    nll("nll_weight", targets, weight=weight)
    nll("nll_weight_ignore_sum", some, weight=weight, reduction="sum")
    nll("nll_weight_none", targets, weight=weight, reduction="none")

    # yes or no
    middle = lambda *shape: torch.rand(*shape) * 0.6 + 0.2
    yes_no = (torch.rand(4, 3) > 0.5).float()
    soft = torch.rand(4, 3)
    each = torch.rand(4, 3) + 0.5
    per_class = torch.rand(3) + 0.5
    pos = torch.rand(3) * 3 + 0.5
    add("bce", lambda x, t: F.binary_cross_entropy(x, t), [middle(4, 3)], fixed=[yes_no])
    add("bce_soft_target_sum", lambda x, t: F.binary_cross_entropy(x, t, reduction="sum"), [middle(4, 3)], fixed=[soft])
    add("bce_weight_none", lambda x, t, w: F.binary_cross_entropy(x, t, weight=w, reduction="none"), [middle(4, 3)], fixed=[yes_no, each])
    add("bce_class_weight", lambda x, t, w: F.binary_cross_entropy(x, t, weight=w), [middle(4, 3)], fixed=[yes_no, per_class])
    add("bce_ends", lambda x, t: F.binary_cross_entropy(x, t, reduction="none"), [torch.tensor([0.0, 1.0, 0.0, 1.0, 1e-30, 0.999999])], fixed=[torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])])
    add("bce_logits", lambda x, t: F.binary_cross_entropy_with_logits(x, t), [torch.randn(4, 3) * 2], fixed=[yes_no])
    add("bce_logits_soft_sum", lambda x, t: F.binary_cross_entropy_with_logits(x, t, reduction="sum"), [torch.randn(4, 3) * 2], fixed=[soft])
    add("bce_logits_pos_weight", lambda x, t, p: F.binary_cross_entropy_with_logits(x, t, pos_weight=p), [torch.randn(4, 3) * 2], fixed=[yes_no, pos])
    add("bce_logits_weight_pos_weight_none", lambda x, t, w, p: F.binary_cross_entropy_with_logits(x, t, weight=w, pos_weight=p, reduction="none"), [torch.randn(4, 3) * 2], fixed=[soft, each, pos])
    add("bce_logits_far", lambda x, t, p: F.binary_cross_entropy_with_logits(x, t, pos_weight=p, reduction="none"), [torch.tensor([[-200.0, -30.0, 0.0], [30.0, 200.0, 90.0]])], fixed=[torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]), pos])

    # spreads of probabilities
    target = torch.softmax(torch.randn(4, 5), 1)
    with_zero = target.clone()
    with_zero[0, 1] = 0.0
    for reduction in ("mean", "sum", "none", "batchmean"):
        if reduction == "mean":
            continue  # PyTorch warns that "mean" is not the true KL divergence; it is recorded below, once
        add(f"kl_{reduction}", lambda x, t, r=reduction: F.kl_div(x, t, reduction=r), [torch.log_softmax(torch.randn(4, 5), 1)], fixed=[with_zero])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        add("kl_mean", lambda x, t: F.kl_div(x, t, reduction="mean"), [torch.log_softmax(torch.randn(4, 5), 1)], fixed=[with_zero])
    add("kl_log_target_batchmean", lambda x, t: F.kl_div(x, t, reduction="batchmean", log_target=True), [torch.log_softmax(torch.randn(4, 5), 1)], fixed=[target.log()])

    # pairs
    labels = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
    pair = lambda: [torch.randn(6, 4), torch.randn(6, 4)]
    add("cosine_embedding", lambda a, b, y: F.cosine_embedding_loss(a, b, y), pair(), fixed=[labels])
    add("cosine_embedding_margin_sum", lambda a, b, y: F.cosine_embedding_loss(a, b, y, margin=-0.3, reduction="sum"), pair(), fixed=[labels])
    add("cosine_embedding_none", lambda a, b, y: F.cosine_embedding_loss(a, b, y, margin=0.2, reduction="none"), pair(), fixed=[labels])
    add("margin_ranking", lambda a, b, y: F.margin_ranking_loss(a, b, y), [torch.randn(6), torch.randn(6)], fixed=[labels])
    add("margin_ranking_margin_sum", lambda a, b, y: F.margin_ranking_loss(a, b, y, margin=0.7, reduction="sum"), [torch.randn(6), torch.randn(6)], fixed=[labels])
    add("margin_ranking_none", lambda a, b, y: F.margin_ranking_loss(a, b, y, margin=0.4, reduction="none"), [torch.randn(6), torch.randn(6)], fixed=[labels])

    # class scores per place: (N, C, d1, ...) with one target per place, flattened (N, d1, ...) row after row
    places = [0, 2, 1, 1, -100, 0, 2, 2, 1, 0, -100, 1]  # (2, 3, 2) targets for (2, 3, 3, 2) scores
    flat = lambda ints, *shape: torch.tensor(ints).reshape(*shape)
    add("ce_places", lambda x: F.cross_entropy(x, flat(places, 2, 3, 2)), [torch.randn(2, 3, 3, 2)], ints=places)
    add("ce_places_weight_smooth_none", lambda x, w: F.cross_entropy(x, flat(places, 2, 3, 2), weight=w, label_smoothing=0.1, reduction="none"), [torch.randn(2, 3, 3, 2)], fixed=[torch.rand(3) + 0.5], ints=places)
    add("nll_places_sum", lambda x: F.nll_loss(x, flat(places[:6], 2, 3), reduction="sum"), [torch.log_softmax(torch.randn(2, 3, 3), 1)], ints=places[:6])
    add("ce_places_plain", lambda x: F.cross_entropy(x, flat(places[:6], 2, 3)), [torch.randn(2, 4, 3)], ints=places[:6])
    add("ce_places_probabilities", lambda x, t: F.cross_entropy(x, t), [torch.randn(2, 3, 4)], fixed=[torch.softmax(torch.randn(2, 3, 4), 1)])
    return c


def layer_cases():
    torch.manual_seed(3)
    F = nn.functional
    c = []
    fn = lambda name, f, inputs, fixed=(): c.append(case(name, None, inputs, call=lambda _, *a: f(*a), fixed=fixed))
    layer = lambda name, made, inputs, call=None, fixed=(): c.append(case(name, shaken(made), inputs, call=call,
                                                                          fixed=fixed))
    # two inputs
    layer("bilinear", nn.Bilinear(3, 4, 5), [torch.randn(2, 3), torch.randn(2, 4)])
    layer("bilinear_no_bias_batch", nn.Bilinear(3, 2, 4, bias=False), [torch.randn(2, 3, 3), torch.randn(2, 3, 2)])
    # ids are fixed whole numbers; only the table has a gradient
    ids = torch.tensor([[0, 2, 5], [2, 1, 2]], dtype=torch.float32)
    layer("embedding_padding", nn.Embedding(6, 3, padding_idx=2), [], call=lambda m, i: m(i.long()), fixed=[ids])
    layer("embedding_padding_negative", nn.Embedding(6, 3, padding_idx=-1), [], call=lambda m, i: m(i.long()),
          fixed=[ids])
    layer("flatten_middle", nn.Flatten(1, 2), [torch.randn(2, 3, 4, 5)])
    layer("flatten_last_two", nn.Flatten(-2, -1), [torch.randn(2, 3, 4)])
    layer("flatten_first", nn.Flatten(0, 1), [torch.randn(2, 3, 4)])
    layer("layer_norm_two_axes", nn.LayerNorm([4, 5]), [torch.randn(2, 3, 4, 5)])
    layer("group_norm", nn.GroupNorm(2, 4), [torch.randn(3, 4, 5)])
    layer("group_norm_image", nn.GroupNorm(3, 6), [torch.randn(2, 6, 3, 3)])
    layer("group_norm_no_affine", nn.GroupNorm(4, 4, affine=False), [torch.randn(2, 4, 6)])
    layer("batch_norm_1d_rows", nn.BatchNorm1d(3), [torch.randn(5, 3)])
    layer("batch_norm_1d_sequences", nn.BatchNorm1d(3, eps=1e-3, momentum=0.3), [torch.randn(4, 3, 5)])
    layer("batch_norm_1d_eval", nn.BatchNorm1d(3).eval(), [torch.randn(4, 3, 5)])
    # F.pad
    x = lambda: torch.randn(1, 2, 4, 5)
    fn("pad_constant", lambda t: F.pad(t, (1, 2)), [torch.randn(2, 3, 4)])
    fn("pad_constant_value_three_axes", lambda t: F.pad(t, (0, 1, 2, 0, 1, 1), value=1.5), [torch.randn(2, 3, 4)])
    fn("pad_negative", lambda t: F.pad(t, (-1, 2, 1, -2)), [torch.randn(2, 3, 4)])
    for mode in ("reflect", "replicate", "circular"):
        fn(f"pad_{mode}", lambda t, m=mode: F.pad(t, (1, 3, 2, 1), mode=m), [x()])
        fn(f"pad_{mode}_one_axis", lambda t, m=mode: F.pad(t, (2, 1), mode=m), [torch.randn(2, 3, 4)])
    # F.normalize
    fn("normalize", F.normalize, [torch.randn(3, 4)])
    fn("normalize_p1_dim0", lambda t: F.normalize(t, p=1.0, dim=0), [torch.randn(3, 4)])
    fn("normalize_p3_last", lambda t: F.normalize(t, p=3.0, dim=-1), [torch.randn(2, 3, 4)])
    zero_row = torch.randn(3, 4)
    zero_row[1] = 0.0
    fn("normalize_zero_row", F.normalize, [zero_row])
    return c


def conv_cases():
    torch.manual_seed(4)
    F = nn.functional
    c = []
    fn = lambda name, f, inputs: c.append(case(name, None, inputs, call=lambda _, *a: f(*a)))
    layer = lambda name, made, x: c.append(case(name, shaken(made), [x]))
    img = lambda *s: torch.randn(*s)

    def apart(*shape):
        """Numbers at least 0.1 apart, so that moving one by the step of the differences never changes a maximum."""
        n = 1
        for size in shape:
            n *= size
        return (torch.randperm(n).float() * 0.1 - n * 0.05).reshape(shape)
    layer("conv1d", nn.Conv1d(3, 4, 3), img(2, 3, 9))
    layer("conv1d_stride_pad_dilation", nn.Conv1d(2, 4, 3, stride=2, padding=2, dilation=2), img(2, 2, 11))
    layer("conv1d_groups_no_bias", nn.Conv1d(4, 6, 2, groups=2, bias=False), img(2, 4, 7))
    layer("conv1d_depthwise", nn.Conv1d(3, 3, 3, padding=1, groups=3), img(2, 3, 6))
    layer("conv2d_dilation", nn.Conv2d(2, 3, 3, dilation=2, padding=1), img(2, 2, 8, 9))
    layer("conv2d_groups", nn.Conv2d(4, 6, 3, groups=2, padding=1, stride=2), img(2, 4, 7, 6))
    layer("conv2d_sides", nn.Conv2d(2, 3, (3, 2), stride=(2, 1), padding=(1, 0), dilation=(1, 2)), img(2, 2, 7, 8))
    layer("conv2d_depthwise", nn.Conv2d(3, 6, 3, groups=3), img(1, 3, 5, 5))
    layer("conv_transpose1d", nn.ConvTranspose1d(3, 2, 3), img(2, 3, 5))
    layer("conv_transpose1d_all", nn.ConvTranspose1d(4, 6, 3, stride=2, padding=1, output_padding=1, groups=2,
                                                     dilation=2), img(2, 4, 5))
    layer("conv_transpose2d", nn.ConvTranspose2d(3, 2, 3), img(2, 3, 4, 4))
    layer("conv_transpose2d_stride_pad", nn.ConvTranspose2d(2, 3, 4, stride=2, padding=1), img(2, 2, 3, 5))
    layer("conv_transpose2d_all", nn.ConvTranspose2d(4, 2, (3, 2), stride=(2, 3), padding=(1, 0),
                                                     output_padding=(1, 2), groups=2, bias=False, dilation=(1, 2)),
          img(1, 4, 3, 4))
    layer("max_pool1d", nn.MaxPool1d(3, stride=2, padding=1), apart(2, 3, 10))
    layer("max_pool1d_dilation_ceil", nn.MaxPool1d(2, stride=2, dilation=2, ceil_mode=True), apart(2, 2, 9))
    layer("max_pool2d_sides", nn.MaxPool2d((3, 2), stride=(2, 1), padding=(1, 0)), apart(2, 2, 7, 6))
    layer("max_pool2d_dilation", nn.MaxPool2d(2, stride=1, dilation=2), apart(1, 2, 6, 6))
    layer("max_pool2d_ceil", nn.MaxPool2d(3, stride=2, ceil_mode=True), apart(1, 2, 8, 6))
    layer("max_pool2d_ceil_pad", nn.MaxPool2d(3, stride=2, padding=1, ceil_mode=True), apart(1, 2, 6, 7))
    layer("avg_pool1d", nn.AvgPool1d(3, stride=2, padding=1), img(2, 3, 10))
    layer("avg_pool1d_no_pad_count_ceil", nn.AvgPool1d(3, stride=2, padding=1, ceil_mode=True,
                                                       count_include_pad=False), img(2, 2, 8))
    layer("avg_pool2d", nn.AvgPool2d(2), img(2, 3, 6, 5))
    layer("avg_pool2d_pad", nn.AvgPool2d(3, stride=2, padding=1), img(2, 2, 7, 6))
    layer("avg_pool2d_pad_not_counted", nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False),
          img(2, 2, 7, 6))
    layer("avg_pool2d_ceil", nn.AvgPool2d((3, 2), stride=2, padding=(1, 0), ceil_mode=True), img(1, 2, 8, 7))
    layer("avg_pool2d_ceil_not_counted", nn.AvgPool2d(3, stride=2, padding=1, ceil_mode=True,
                                                      count_include_pad=False), img(1, 2, 6, 6))
    layer("adaptive_avg_pool1d", nn.AdaptiveAvgPool1d(4), img(2, 3, 10))
    layer("adaptive_avg_pool2d", nn.AdaptiveAvgPool2d((3, 4)), img(2, 2, 7, 9))
    layer("adaptive_avg_pool2d_one", nn.AdaptiveAvgPool2d(1), img(2, 3, 5, 4))
    layer("adaptive_avg_pool2d_bigger", nn.AdaptiveAvgPool2d((5, 3)), img(1, 2, 3, 2))
    fn("f_conv2d_all", lambda x, w, b: F.conv2d(x, w, b, stride=(1, 2), padding=(2, 1), dilation=(2, 1), groups=2),
       [img(2, 4, 6, 7), img(4, 2, 3, 3), img(4)])
    fn("f_conv_transpose2d", lambda x, w: F.conv_transpose2d(x, w, stride=2, padding=1, output_padding=1),
       [img(2, 3, 3, 3), img(3, 2, 3, 3)])
    return c


def sequence_cases():
    torch.manual_seed(5)
    F = nn.functional
    c = []
    flat = lambda *ts: torch.cat([t.reshape(-1) for t in ts])
    fn = lambda name, f, inputs, fixed=(): c.append(case(name, None, inputs, call=lambda _, *a: f(*a), fixed=fixed))
    layer = lambda name, made, inputs, call=None, fixed=(): c.append(case(name, shaken(made), inputs, call=call,
                                                                          fixed=fixed))
    r = torch.randn
    fn("sdpa", F.scaled_dot_product_attention, [r(2, 3, 4, 5), r(2, 3, 6, 5), r(2, 3, 6, 7)])
    fn("sdpa_causal", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
       [r(2, 5, 4), r(2, 5, 4), r(2, 5, 3)])
    fn("sdpa_causal_fewer_queries", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
       [r(2, 4, 4), r(2, 6, 4), r(2, 6, 4)])
    fn("sdpa_causal_more_queries", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
       [r(1, 6, 4), r(1, 4, 4), r(1, 4, 4)])
    fn("sdpa_mask_scale", lambda q, k, v, m: F.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=0.3),
       [r(2, 2, 4, 5), r(2, 2, 6, 5), r(2, 2, 6, 5)], fixed=[r(4, 6)])
    fn("sdpa_broadcast", F.scaled_dot_product_attention, [r(2, 3, 4, 5), r(1, 6, 5), r(1, 6, 5)])
    # MultiheadAttention: output and weights joined, so both are compared and both carry gradients
    mha = lambda *a, **k: nn.MultiheadAttention(*a, **k)
    layer("mha_self", mha(8, 2), [r(5, 2, 8)], call=lambda m, x: flat(*m(x, x, x)))
    layer("mha_cross_masks_heads", mha(8, 4, batch_first=True), [r(2, 4, 8), r(2, 6, 8), r(2, 6, 8)],
          call=lambda m, q, k, v, pad, am: flat(*m(q, k, v, key_padding_mask=pad.bool(), attn_mask=am,
                                                    average_attn_weights=False)),
          fixed=[torch.tensor([[0.0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 0, 0]]), r(4, 6)])
    causal5 = nn.Transformer.generate_square_subsequent_mask(5)
    layer("mha_single_causal", mha(6, 3), [r(5, 6)],
          call=lambda m, x: flat(*m(x, x, x, attn_mask=causal5, is_causal=True)))
    layer("mha_no_bias", mha(6, 2, bias=False, batch_first=True), [r(2, 3, 6)],
          call=lambda m, x: m(x, x, x, need_weights=False)[0])
    # TransformerEncoderLayer in training mode with dropout 0: no fast path, every gradient
    tel = lambda **k: nn.TransformerEncoderLayer(8, 2, dim_feedforward=16, dropout=0.0, **k)
    layer("encoder_layer", tel(), [r(5, 2, 8)])
    layer("encoder_layer_gelu_norm_first_padding", tel(activation="gelu", norm_first=True, batch_first=True),
          [r(2, 5, 8)], call=lambda m, x, pad: m(x, src_key_padding_mask=pad.bool()),
          fixed=[torch.tensor([[0.0, 0, 0, 1, 1], [0, 0, 0, 0, 0]])])
    layer("encoder_layer_causal_no_bias", tel(bias=False), [r(5, 2, 8)],
          call=lambda m, x: m(x, src_mask=causal5, is_causal=True))
    # recurrent layers: the output and the last states joined

    def rnn(m, x, *start):
        output, last = m(x, *start)
        return flat(output, *(last if isinstance(last, tuple) else (last,)))

    layer("rnn_tanh_h0", nn.RNN(3, 4), [r(5, 2, 3), r(1, 2, 4)], call=lambda m, x, h: rnn(m, x, h))
    layer("rnn_relu_two_layers_both_ways", nn.RNN(3, 4, num_layers=2, nonlinearity="relu", batch_first=True,
                                                  bidirectional=True), [r(2, 5, 3)], call=rnn)
    layer("lstm_h0_c0", nn.LSTM(3, 4), [r(5, 2, 3), r(1, 2, 4), r(1, 2, 4)],
          call=lambda m, x, h, cc: rnn(m, x, (h, cc)))
    layer("lstm_two_layers_both_ways", nn.LSTM(3, 4, num_layers=2, batch_first=True, bidirectional=True),
          [r(2, 5, 3)], call=rnn)
    layer("lstm_single", nn.LSTM(3, 5), [r(6, 3)], call=rnn)
    layer("gru_h0", nn.GRU(3, 4), [r(5, 2, 3), r(1, 2, 4)], call=lambda m, x, h: rnn(m, x, h))
    layer("gru_two_layers_both_ways_no_bias", nn.GRU(3, 4, num_layers=2, bias=False, bidirectional=True),
          [r(4, 2, 3)], call=rnn)
    return c


FILES = {"init": init_cases, "activations": activation_cases, "losses": loss_cases, "layers": layer_cases, "conv": conv_cases, "sequence": sequence_cases}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or FILES:
        cases = FILES[name]()
        lines = ",\n".join(json.dumps(one) for one in cases)  # one case per line: a changed case is one changed line
        (OUT / f"{name}.json").write_text('{"torch": "%s", "cases": [\n%s\n]}\n' % (torch.__version__, lines))
        print(f"{name}.json: {len(cases)} cases")
