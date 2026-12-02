"""GSQ: Gumbel-Softmax code refinement and its block refiner."""

import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import nn

from neuropress.block_pipeline import BlockQuantizationPipeline
from neuropress.gsq_refiner import GSQGroup, GSQRefiner
from neuropress.methods.gsq import (
    GSQConfig,
    GumbelCodes,
    Lion,
    candidate_mode,
    evaluate_codes,
    fit_gumbel_codes,
)
from neuropress.pipeline import QuantizationPipeline
from neuropress.recipe_config import QuantizationRecipeConfig


def test_lion_step_matches_the_update_rule():
    p = nn.Parameter(torch.tensor([1.0, -2.0, 0.5]))
    opt = Lion([p], lr=0.1, betas=(0.9, 0.99), weight_decay=0.5)
    p.grad = torch.tensor([0.3, -0.1, 0.0])
    opt.step()
    expected = torch.tensor([1.0, -2.0, 0.5]) * (1 - 0.05) - 0.1 * torch.tensor(
        [1.0, -1.0, 0.0]
    )
    torch.testing.assert_close(p.detach(), expected)
    torch.testing.assert_close(
        opt.state[p]["exp_avg"], 0.01 * torch.tensor([0.3, -0.1, 0.0])
    )


def _rtn(weight, nbits, group):
    rows, cols = weight.shape
    g = weight.reshape(rows, cols // group, group)
    qmax = 2 ** (nbits - 1)
    scale = g.abs().amax(-1) / qmax
    levels = (g / scale[..., None]).round().clamp(-qmax, qmax - 1)
    return levels.reshape(rows, cols).to(torch.int32), scale


@pytest.mark.parametrize("nbits", [2, 3])
def test_strong_prior_starts_at_the_given_levels(nbits):
    torch.manual_seed(0)
    levels, scale = _rtn(torch.randn(8, 64), nbits, 32)
    config = GSQConfig(init_strength=100.0)
    lo, hi = -(2 ** (nbits - 1)), 2 ** (nbits - 1) - 1
    codes = GumbelCodes(
        levels, scale, lo, hi, candidate_mode(hi - lo + 1, config), config
    )
    assert codes.mode == ("full" if nbits == 2 else "shift")
    assert codes.logits.shape[0] == (4 if nbits == 2 else 5)
    assert torch.equal(codes.hard_levels(), levels)
    torch.testing.assert_close(codes.hard(), codes.initial())


def test_shifts_never_leave_the_grid():
    levels = torch.tensor([[-4, 3, 0, 2]] * 2)
    scale = torch.ones(2, 1)
    codes = GumbelCodes(levels, scale, -4, 3, "shift", GSQConfig())
    with torch.no_grad():
        codes.logits.zero_()
        codes.logits[0] = 10.0  # shift -2: out of range for -4
        codes.logits[4, :, 1] = 20.0  # shift +2: out of range for 3
    hard = codes.hard_levels()
    assert hard.min() >= -4 and hard.max() <= 3
    assert hard[0, 0] == -4 and hard[0, 2] == -2 and hard[0, 3] == 0
    assert hard[0, 1] == 1  # +2 masked; the best valid shift is -2
    soft = codes.soft(0.05, 500.0)
    assert soft.min() >= -4 - 1e-4 and soft.max() <= 3 + 1e-4


def test_soft_weight_is_differentiable_in_logits_and_scales():
    torch.manual_seed(1)
    levels, scale = _rtn(torch.randn(4, 32), 2, 16)
    codes = GumbelCodes(levels, scale, -2, 1, "full", GSQConfig())
    codes.soft(2.0, 100.0).square().sum().backward()
    assert codes.logits.grad.abs().sum() > 0
    assert codes.scale.grad.abs().sum() > 0


@pytest.mark.parametrize("nbits", [2, 3])
def test_fit_lowers_the_output_error_of_rtn_codes(nbits):
    torch.manual_seed(2)
    weight = torch.randn(16, 64)
    # anisotropic inputs, so that RTN is far from the output-optimal codes
    x = [torch.randn(32, 64) * torch.linspace(0.1, 3.0, 64) for _ in range(8)]
    levels, scale = _rtn(weight, nbits, 32)
    lo, hi = -(2 ** (nbits - 1)), 2 ** (nbits - 1) - 1
    config = GSQConfig(epochs=40, batch_size=2, lr_logits=2e-3, lr_scales=1e-3)
    codes = {
        "w": GumbelCodes(
            levels, scale, lo, hi, candidate_mode(hi - lo + 1, config), config
        )
    }

    def loss(weights, i):
        return (x[i] @ weights["w"].t() - x[i] @ weight.t()).square().mean()

    start = evaluate_codes({"w": codes["w"].initial()}, loss, len(x))
    history = fit_gumbel_codes(
        codes, loss, len(x), config, generator=torch.Generator().manual_seed(0)
    )
    fitted = evaluate_codes({"w": codes["w"].hard()}, loss, len(x))
    assert len(history) == config.epochs
    # exact coordinate descent over the levels (fixed scales) reaches 0.84 / 0.80 here
    assert fitted < 0.9 * start


class _Block(nn.Module):
    """Attention-like and MLP-like pairs with a residual, called with keywords."""

    def __init__(self, width=64, hidden=128):
        super().__init__()
        self.attn = nn.ModuleDict(
            {
                "v": nn.Linear(width, width, bias=False),
                "o": nn.Linear(width, width, bias=False),
            }
        )
        self.mix = _Pair(self.attn)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, hidden_states, gain):
        h = hidden_states + self.mix(hidden_states) * gain
        return h + self.down(torch.relu(self.up(h)))


class _Pair(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = [attn]  # list: one owner in the module tree

    def forward(self, x):
        return self.attn[0]["o"](torch.tanh(self.attn[0]["v"](x)))


def _recipe(nbits=2, transform=None):
    return QuantizationRecipeConfig.model_validate(
        {
            "estimator": {
                "type": "gptq",
                "group_size": 32,
                "nbits": nbits,
                "symmetric": True,
                "weight_transform": transform,
            },
            "kernel_lowering": None,
        }
    )


STAGES = (("attn.v", "attn.o"), ("up", "down"))
GROUPS = (GSQGroup(("attn.v", "attn.o"), objective="mix"), GSQGroup(("up", "down")))


def _batches(n=6):
    torch.manual_seed(3)
    return [
        {
            "hidden_states": torch.randn(1, 24, 64) * torch.linspace(0.2, 2.0, 64),
            "gain": 0.5,
        }
        for _ in range(n)
    ]


def _block_error(block, reference, batches):
    with torch.no_grad():
        return sum(
            (block(**b) - reference(**b)).square().mean().item() for b in batches
        )


@pytest.mark.parametrize("transform", [None, "q2_0_packed"])
def test_refiner_lowers_block_error_and_keeps_the_format(transform):
    torch.manual_seed(4)
    float_block = _Block().eval()
    batches = _batches()
    results = {}
    for use in (False, True):
        refiner = (
            GSQRefiner(
                GROUPS,
                GSQConfig(epochs=15, batch_size=2, lr_logits=1e-3, lr_scales=5e-4),
            )
            if use
            else None
        )
        runner = BlockQuantizationPipeline(
            _recipe(transform=transform), stages=STAGES, refiner=refiner
        )
        block = deepcopy(float_block)
        (result,) = list(runner.run([("b", block)], batches))
        assert not result.kept_float
        results[use] = (_block_error(result.model, float_block, batches), refiner)
    gptq, (gsq, refiner) = results[False][0], results[True]
    assert gsq < gptq
    assert [r["targets"] for r in refiner.history] == [g.targets for g in GROUPS]
    for record in refiner.history:
        assert record["kept"] and record["fitted_loss"] < record["start_loss"]


def test_refined_plan_is_what_the_adapter_applies():
    block = _Block().eval()
    batches = _batches(4)
    seen = {}

    class Recording(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            super().refine(block, plan, batches, teacher, device=device, name=name)
            for path, qw in plan.weight_assignments.items():
                seen[path] = qw.scheme.dequantize(qw.codes, torch.float32).reshape(
                    block.get_submodule(path).weight.shape
                )

    refiner = Recording(GROUPS, GSQConfig(epochs=2, batch_size=2))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    (result,) = list(runner.run([("b", block)], batches))
    assert set(seen) == {p for s in STAGES for p in s}
    for path, dense in seen.items():
        torch.testing.assert_close(
            result.model.get_submodule(path).weight.float(), dense
        )


def test_planned_weights_outside_groups_are_used_quantized():
    block = _Block().eval()
    batches = _batches(2)
    refiner = GSQRefiner(
        (GSQGroup(("attn.o",), objective="mix"),), GSQConfig(epochs=1, batch_size=1)
    )
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    calls = []
    original = refiner._fixed_weights

    def spy(block, plan, exclude, device, tied, memo):
        fixed = original(block, plan, exclude, device, tied, memo)
        calls.append(set(fixed))
        return fixed

    refiner._fixed_weights = spy
    list(runner.run([("b", block)], batches))
    assert calls == [{"attn.v.weight"}]


def test_groups_and_stages_are_validated():
    with pytest.raises(ValueError, match="distinct"):
        GSQRefiner((GSQGroup(("a",)), GSQGroup(("a", "b"))))
    with pytest.raises(ValueError, match="either"):
        BlockQuantizationPipeline(_recipe(), target_paths=("a",), stages=(("a",),))
    with pytest.raises(ValueError, match="sequential"):
        BlockQuantizationPipeline(
            _recipe(), input_source="float", refiner=GSQRefiner(GROUPS)
        )
    refiner = GSQRefiner((GSQGroup(("attn.o", "up")),), GSQConfig(epochs=1))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    with pytest.raises(ValueError, match="spans pipeline stages"):
        list(runner.run([("b", _Block().eval())], _batches(2)))


def test_refine_plan_runs_between_estimation_and_adaptation():
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(64, 32, bias=False)).eval()
    weight = model[0].weight.detach().clone()
    seen = []

    def refine(plan):
        seen.append(set(plan.weight_assignments))
        assert torch.equal(model[0].weight, weight)  # not adapted yet
        qw = plan.weight_assignments["0"]
        plan.weight_assignments["0"] = type(qw)(
            codes=torch.full_like(qw.codes, int(qw.scheme.zero_point.flatten()[0]) + 1),
            scheme=qw.scheme,
            dtype=qw.dtype,
            destination=qw.destination,
        )

    QuantizationPipeline(_recipe().build()).run(
        model, [torch.randn(1, 8, 64)], refine_plan=refine
    )
    assert seen == [{"0"}]
    scale = model[0].weight.detach().reshape(32, 2, 32)
    assert (scale > 0).all()  # every level is +1: the weight is the scale itself


@pytest.mark.parametrize("shift", [False, True])
def test_relaxation_backward_matches_autograd(shift):
    from neuropress.methods.gsq import _Relax, _relaxed_level

    torch.manual_seed(6)
    init = torch.randint(-4, 4, (6, 8)).to(torch.int8)
    candidates = torch.arange(-2.0, 3.0) if shift else torch.arange(-4.0, 4.0)
    logits = torch.randn(len(candidates), 6, 8, requires_grad=True)
    uniform = torch.rand(logits.shape)
    scalars = torch.tensor([1 / 0.7, 3.0])
    grad = torch.randn(6, 8)
    args = (uniform, init, candidates, scalars, -4, 3, shift)
    expected = torch.autograd.grad(
        (_relaxed_level(logits, *args) * grad).sum(), logits
    )[0]
    level = _Relax.apply(logits, *args)
    torch.testing.assert_close(level, _relaxed_level(logits, *args))
    (actual,) = torch.autograd.grad((level * grad).sum(), logits)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_group_paths_missing_from_the_block_are_rejected():
    refiner = GSQRefiner((GSQGroup(("attn.v", "attn.typo")),), GSQConfig(epochs=1))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    with pytest.raises(ValueError, match="not in the block"):
        list(runner.run([("b", _Block().eval())], _batches(2)))


def test_targets_kept_float_leave_the_rest_of_the_group_fitted():
    class DropDown(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            if "down" in plan.weight_assignments:
                del plan.weight_assignments["down"]
                plan.kept_float["down"] = "test"
            super().refine(block, plan, batches, teacher, device=device, name=name)

    refiner = DropDown(GROUPS, GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert [r["targets"] for r in refiner.history] == [("attn.v", "attn.o"), ("up",)]


def test_groups_of_different_stages_draw_different_seeds():
    refiner = GSQRefiner(GROUPS, GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert len({r["seed"] for r in refiner.history}) == 2


def test_scales_keep_their_sign():
    levels, scale = _rtn(torch.randn(4, 64), 3, 32)
    codes = GumbelCodes(levels, scale, -4, 3, "shift", GSQConfig())
    with torch.no_grad():
        codes.scale.mul_(-1.0)
    codes.clamp_scale()
    torch.testing.assert_close(codes.scale.detach(), scale * 1e-3)


def test_fit_runs_inside_no_grad():
    torch.manual_seed(1)
    weight = torch.randn(8, 64)
    levels, scale = _rtn(weight, 3, 32)
    codes = {"w": GumbelCodes(levels, scale, -4, 3, "shift", GSQConfig())}
    x = torch.randn(16, 64)

    def loss(weights, i):
        return (x @ weights["w"].t() - x @ weight.t()).square().mean()

    with torch.no_grad():
        history = fit_gumbel_codes(codes, loss, 2, GSQConfig(epochs=2, batch_size=1))
    assert len(history) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled kernels need CUDA")
def test_many_weight_shapes_compile_without_hitting_the_recompile_limit():
    torch.manual_seed(2)
    config = GSQConfig(epochs=1, batch_size=1)
    for rows in range(4, 4 + 12):
        weight = torch.randn(rows, 64, device="cuda")
        levels, scale = _rtn(weight, 3, 32)
        codes = {"w": GumbelCodes(levels, scale, -4, 3, "shift", config)}

        def loss(weights, i, weight=weight):
            return (weights["w"] - weight).square().mean()

        fit_gumbel_codes(codes, loss, 1, config)


# "up" reaches up but not down: the case that used to pass silently.
@pytest.mark.parametrize("objective", ["mix", "up"])
def test_an_objective_upstream_of_its_targets_is_refused(objective):
    refiner = GSQRefiner(
        (GSQGroup(("up", "down"), objective=objective),), GSQConfig(epochs=1)
    )
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    with pytest.raises(ValueError, match="does not depend on"):
        list(runner.run([("b", _Block().eval())], _batches(2)))


def test_a_tie_keeps_the_gptq_codes(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    monkeypatch.setattr(gsq_refiner, "evaluate_codes", lambda *a, **k: 1.0)
    group = (GSQGroup(("up", "down")),)
    plans = {}

    class Spy(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            before = {
                p: plan.weight_assignments[p].codes.clone()
                for p in plan.weight_assignments
            }
            super().refine(block, plan, batches, teacher, device=device, name=name)
            plans.update(
                {p: (before[p], plan.weight_assignments[p].codes) for p in before}
            )

    refiner = Spy(group, GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert refiner.history[0]["kept"] is False
    for before, after in plans.values():
        assert torch.equal(before, after)


def test_weights_that_are_not_2d_are_refused():
    class ConvBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(64, 64, 3, padding=1, bias=False)

        def forward(self, hidden_states, gain):
            x = hidden_states.transpose(1, 2)[..., None]
            return self.conv(x)[..., 0].transpose(1, 2) * gain

    refiner = GSQRefiner((GSQGroup(("conv",)),), GSQConfig(epochs=1))
    recipe = _recipe()
    recipe = recipe.model_copy(
        update={"estimator": recipe.estimator.model_copy(update={"target": "conv2d"})}
    )
    runner = BlockQuantizationPipeline(recipe, stages=(("conv",),), refiner=refiner)
    with pytest.raises(ValueError, match="2-D weights"):
        list(runner.run([("b", ConvBlock().eval())], _batches(2)))


def test_the_teacher_leaves_the_device_before_the_fit(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    events = []
    fit = gsq_refiner.fit_gumbel_codes

    def spy_fit(*args, **kwargs):
        events.append("fit")
        return fit(*args, **kwargs)

    monkeypatch.setattr(gsq_refiner, "fit_gumbel_codes", spy_fit)

    class Spy(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            def placed():
                module = teacher()
                cpu = module.cpu

                def record():
                    events.append("teacher to host")
                    return cpu()

                module.cpu = record
                return module

            super().refine(block, plan, batches, placed, device=device, name=name)

    refiner = Spy((GSQGroup(("up", "down")),), GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert events[:2] == ["teacher to host", "fit"]


def test_an_unreached_target_is_refused_before_any_step(monkeypatch):
    import neuropress.methods.gsq as gsq

    steps = []
    monkeypatch.setattr(gsq.Lion, "step", lambda self, *a, **k: steps.append(1))
    refiner = GSQRefiner(
        (GSQGroup(("up", "down"), objective="up"),), GSQConfig(epochs=3)
    )
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    with pytest.raises(ValueError, match=r"does not depend on \['down'\]"):
        list(runner.run([("b", _Block().eval())], _batches(4)))
    assert steps == []


def test_a_flat_tuple_of_stage_paths_is_refused():
    with pytest.raises(ValueError, match="tuple of stages"):
        BlockQuantizationPipeline(
            _recipe(), input_source="sequential", stages=("attn.v", "attn.o")
        )


def test_the_cache_device_is_not_part_of_the_fingerprint():
    assert repr(GSQRefiner(GROUPS, cache_device="cpu")) == repr(GSQRefiner(GROUPS))


def test_a_finite_fit_beats_a_non_finite_start(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    losses = iter([float("nan"), 1.0])
    monkeypatch.setattr(gsq_refiner, "evaluate_codes", lambda *a, **k: next(losses))
    refiner = GSQRefiner(
        (GSQGroup(("attn.v", "attn.o"), objective="mix"),),
        GSQConfig(epochs=1, batch_size=2),
    )
    runner = BlockQuantizationPipeline(_recipe(), stages=(STAGES[0],), refiner=refiner)
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert refiner.history[0]["kept"] is True


def test_targets_in_no_explicit_stage_are_reported_float():
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=(STAGES[0],)
    )
    (result,) = runner.run([("b", _Block().eval())], _batches(2))
    assert result.kept_float == {
        "up": "in no explicit stage",
        "down": "in no explicit stage",
    }


def test_a_group_no_stage_plans_is_refused():
    refiner = GSQRefiner(GROUPS, GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(_recipe(), stages=(STAGES[0],), refiner=refiner)
    with pytest.raises(
        ValueError, match=r"no stage planned the groups \[\('up', 'down'\)\]"
    ):
        list(runner.run([("b", _Block().eval())], _batches(2)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs two devices")
def test_refine_puts_each_tensor_back_on_its_own_device():
    from neuropress.gsq_refiner import _placement, _restore

    block = _Block()
    block.register_buffer("table", torch.ones(3))
    placement = _placement(block)
    placement["up.weight"] = torch.device("cuda", 0)
    placement["table"] = torch.device("cuda", 0)
    weight = block.up.weight
    _restore(block, placement)
    assert block.up.weight is weight and weight.device.type == "cuda"
    assert block.table.device.type == "cuda"
    assert block.down.weight.device.type == "cpu"


def test_restoring_placement_keeps_parameters_and_ties():
    from neuropress.gsq_refiner import _placement, _restore

    block = _Block()
    block.down.weight = nn.Parameter(block.up.weight.t().contiguous())
    block.tied = nn.Linear(64, 128, bias=False)
    block.tied.weight = block.up.weight
    placement = _placement(block)
    params = dict(block.named_parameters(remove_duplicate=False))
    _restore(block, placement)
    assert block.tied.weight is block.up.weight
    for name, p in block.named_parameters(remove_duplicate=False):
        assert p is params[name]


def test_a_composite_recipe_reports_targets_in_no_stage():
    recipe = QuantizationRecipeConfig.model_validate(
        {
            "estimator": {
                "type": "composite",
                "methods": [
                    {"type": "gptq", "group_size": 32, "nbits": 2, "symmetric": True},
                    {"type": "min_max_zp_weight", "target": "embedding", "nbits": 8},
                ],
            },
            "kernel_lowering": None,
        }
    )
    runner = BlockQuantizationPipeline(
        recipe, input_source="sequential", stages=(STAGES[0],)
    )
    (result,) = runner.run([("b", _Block().eval())], _batches(2))
    assert result.kept_float == {
        "up": "in no explicit stage",
        "down": "in no explicit stage",
    }


def test_neighbours_planned_in_other_formats_are_used_as_installed(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    replacement = torch.randn(4, 4)
    linear = nn.Linear(4, 4)
    assert gsq_refiner._dense(replacement, "w", linear) is replacement

    class Packed:  # stands for a torch_to_nnef QTensor (VQ, packed trellis)
        def decompress(self):
            return replacement * 2

    monkeypatch.setattr(gsq_refiner, "QTensor", Packed)
    torch.testing.assert_close(
        gsq_refiner._dense(Packed(), "w", linear), replacement * 2
    )


def test_a_failed_block_run_does_not_leave_its_groups_planned(monkeypatch):
    refiner = GSQRefiner(GROUPS, GSQConfig(epochs=1, batch_size=2))
    fit = GSQRefiner._fit
    calls = []

    def failing_fit(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # the MLP group, in the second stage
            raise RuntimeError("out of memory")
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(GSQRefiner, "_fit", failing_fit)
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    with pytest.raises(RuntimeError, match="out of memory"):
        list(runner.run([("b", _Block().eval())], _batches(2)))
    monkeypatch.setattr(GSQRefiner, "_fit", fit)
    runner = BlockQuantizationPipeline(_recipe(), stages=(STAGES[0],), refiner=refiner)
    with pytest.raises(ValueError, match="no stage planned"):
        list(runner.run([("b", _Block().eval())], _batches(2)))


def test_a_group_kept_float_across_stages_is_not_refused():
    class AllFloat(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            for path in ("attn.o", "up"):
                if path in plan.weight_assignments:
                    del plan.weight_assignments[path]
                    plan.kept_float[path] = "test"
            super().refine(block, plan, batches, teacher, device=device, name=name)

    refiner = AllFloat((GSQGroup(("attn.o", "up")),), GSQConfig(epochs=1))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert refiner.history == []


def test_a_non_finite_fit_is_never_kept(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    losses = iter([1.0, float("nan")])
    monkeypatch.setattr(gsq_refiner, "evaluate_codes", lambda *a, **k: next(losses))
    refiner = GSQRefiner(
        (GSQGroup(("attn.v", "attn.o"), objective="mix"),),
        GSQConfig(epochs=1, batch_size=2),
        keep_better=False,
    )
    runner = BlockQuantizationPipeline(_recipe(), stages=(STAGES[0],), refiner=refiner)
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert refiner.history[0]["kept"] is False


def test_a_bare_string_of_targets_is_refused():
    with pytest.raises(ValueError, match="tuple of module paths"):
        GSQRefiner((GSQGroup("mlp.down_proj"),))


def test_malformed_targets_and_groups_are_refused_by_form():
    with pytest.raises(ValueError, match="tuple of module paths"):
        GSQGroup(None)
    with pytest.raises(ValueError, match="at least one target"):
        GSQGroup(())
    with pytest.raises(ValueError, match="not a single group"):
        GSQRefiner(GSQGroup(("up",)))
    with pytest.raises(ValueError, match="not a single group"):
        GSQRefiner({"layers.*": GSQGroup(("up",))})
    with pytest.raises(ValueError, match="must all be GSQGroup"):
        GSQRefiner(("up", "down"))
    with pytest.raises(ValueError, match="not None"):
        GSQRefiner({"layers.*": None})
    with pytest.raises(ValueError, match=r"module paths \(str\)"):
        GSQGroup([["up"]])
    with pytest.raises(ValueError, match="distinct targets"):
        GSQRefiner((GSQGroup(("up",)), GSQGroup(("up", "down"))))


def test_the_start_is_judged_as_the_export_decodes_it(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    made, judged = [], []
    init = gsq_refiner.GumbelCodes.__init__
    evaluate = gsq_refiner.evaluate_codes

    def record(self, *args, **kwargs):
        init(self, *args, **kwargs)
        made.append(self)

    def spy(weights, loss, n):
        if not judged:  # the start: GPTQ codes at their scales
            codes = made[0]
            expected = codes.init.float() * codes._expand(
                codes.scale.detach().half().float()
            )
            judged.append((weights["attn.o"], expected))
        return evaluate(weights, loss, n)

    monkeypatch.setattr(gsq_refiner.GumbelCodes, "__init__", record)
    monkeypatch.setattr(gsq_refiner, "evaluate_codes", spy)
    refiner = GSQRefiner(
        (GSQGroup(("attn.o",), objective="mix"),), GSQConfig(epochs=1, batch_size=2)
    )
    runner = BlockQuantizationPipeline(
        _recipe(nbits=4, transform="q4_0"), stages=(STAGES[0],), refiner=refiner
    )
    list(runner.run([("b", _Block().eval())], _batches(2)))
    ((start, expected),) = judged
    torch.testing.assert_close(start, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "settings",
    [
        {"logits_dtype": torch.bfloat16},
        {"logits_dtype": torch.float16},
        {"lr_logits": 0.0},
        {"lr_scales": -1e-5},
        {"logit_scale": (0.0, 500.0)},
        {"min_lr_ratio": 1.5},
        {"weight_decay": -1.0},
        {"betas": (0.9, 1.0)},
    ],
)
def test_settings_that_cannot_fit_are_refused(settings):
    with pytest.raises(ValueError):
        GSQConfig(**settings)


def test_a_short_last_step_weighs_its_items_like_the_others():
    weight = torch.randn(4, 32)
    levels, scale = _rtn(weight, 2, 32)
    config = GSQConfig(epochs=1, batch_size=2)
    codes = {"w": GumbelCodes(levels, scale, -2, 1, candidate_mode(4, config), config)}
    weights_seen = []

    def loss(weights, i):
        out = weights["w"].sum() * 0 + 1.0
        out.register_hook(lambda g: weights_seen.append(float(g)))
        return out

    fit_gumbel_codes(codes, loss, 3, config, generator=torch.Generator().manual_seed(0))
    # the first call is the up-front objective probe; then three items at
    # batch size 2, the third alone in the last step
    assert len(weights_seen) == 4
    assert len(set(weights_seen[1:])) == 1


def test_a_shared_buffer_returns_to_its_device_under_every_name():
    from neuropress.gsq_refiner import _placement

    block = _Block()
    table = torch.ones(3)
    block.attn["v"].register_buffer("table", table)
    block.up.register_buffer("table", table)
    placement = _placement(block)
    assert "attn.v.table" in placement and "up.table" in placement


@pytest.mark.parametrize(
    "stages",
    [
        (("attn",), ("up", "down")),  # a parent module, not a target
        (("attn.v", "attn.o"), ("up", "down"), ("missing",)),
        (("attn.v", "attn.o"), ("up",), ("up.weight",)),
    ],
)
def test_stage_paths_must_be_estimator_targets(stages):
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=stages
    )
    with pytest.raises(ValueError, match="not estimator targets"):
        list(runner.run([("b", _Block().eval())], _batches(2)))


@pytest.mark.parametrize("listed", [("alias",), ("up",)])
def test_a_tied_alias_shares_the_stage_of_its_target(listed):
    def block():
        b = _Block().eval()
        b.alias = nn.Linear(64, 128, bias=False)
        b.alias.weight = b.up.weight
        return b

    stages = (("attn.v", "attn.o", *listed, "down"),)
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=stages
    )
    with pytest.raises(
        ValueError, match=r"tied paths in different stages.*'alias': 'up'"
    ):
        list(runner.run([("b", block())], _batches(2)))
    stages = (("attn.v", "attn.o", "up", "alias", "down"),)
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=stages
    )
    (result,) = runner.run([("b", block())], _batches(2))
    assert result.kept_float == {}
    assert result.model.alias.weight is result.model.up.weight


def test_a_refiner_without_a_stable_repr_is_refused_for_checkpoints(tmp_path):
    class Plain:
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            pass

    runner = BlockQuantizationPipeline(
        _recipe(), stages=STAGES, refiner=Plain(), checkpoint_dir=tmp_path, run_id="t"
    )
    with pytest.raises(ValueError, match="no stable repr"):
        list(runner.run([("b", _Block().eval())], _batches(2)))

    class Named(Plain):
        def fingerprint(self):
            return "named-v1"

    runner = BlockQuantizationPipeline(
        _recipe(), stages=STAGES, refiner=Named(), checkpoint_dir=tmp_path, run_id="t"
    )
    list(runner.run([("b", _Block().eval())], _batches(2)))


def _tied_block():
    b = _Block().eval()
    b.alias = nn.Linear(64, 128, bias=False)
    b.alias.weight = b.up.weight
    return b


TIED_STAGES = (("attn.v", "attn.o", "up", "alias", "down"),)


@pytest.mark.parametrize("target", ["up", "alias", None])
def test_a_tied_pair_in_a_stage_is_fitted_and_stays_tied(target):
    groups = (
        (GSQGroup(("attn.v", "attn.o"), objective="mix"),)
        if target is None
        else (GSQGroup((target, "down")),)
    )
    refiner = GSQRefiner(groups, GSQConfig(epochs=1, batch_size=2), keep_better=False)
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=TIED_STAGES, refiner=refiner
    )
    plans = []
    refine = refiner.refine

    def spy(block, plan, *args, **kwargs):
        refine(block, plan, *args, **kwargs)
        plans.append(dict(plan.weight_assignments))

    refiner.refine = spy
    (result,) = runner.run([("b", _tied_block())], _batches(2))
    assert refiner.history[0]["kept"] is True
    (plan,) = plans
    assert plan["alias"] is plan["up"]
    assert result.model.alias.weight is result.model.up.weight


def test_groups_sharing_a_tied_weight_are_refused():
    refiner = GSQRefiner(
        (GSQGroup(("up",)), GSQGroup(("alias", "down"))), GSQConfig(epochs=1)
    )
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=TIED_STAGES, refiner=refiner
    )
    with pytest.raises(ValueError, match="share the tied weight"):
        list(runner.run([("b", _tied_block())], _batches(2)))


def test_aliases_of_targets_in_no_stage_are_kept_float():
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=(("attn.v", "attn.o", "down"),)
    )
    (result,) = runner.run([("b", _tied_block())], _batches(2))
    assert set(result.kept_float) == {"up", "alias"}


def test_a_zero_starting_scale_stays_zero():
    levels = torch.zeros(2, 32, dtype=torch.int32)
    scale = torch.tensor([[0.0], [0.5]])
    config = GSQConfig()
    codes = GumbelCodes(levels, scale, -2, 1, candidate_mode(4, config), config)
    with torch.no_grad():
        codes.scale.fill_(0.3)
    codes.clamp_scale()
    assert codes.scale.flatten().tolist() == [0.0, pytest.approx(0.3)]


def test_the_plan_is_kept_when_the_refiner_raises():
    model = nn.Sequential(nn.Linear(64, 32, bias=False)).eval()

    def refine(plan):
        raise RuntimeError("refiner failed")

    pipeline = QuantizationPipeline(_recipe().build())
    with pytest.raises(RuntimeError, match="refiner failed"):
        pipeline.run(model, [torch.randn(1, 8, 64)], refine_plan=refine)
    assert set(pipeline.last_plan.weight_assignments) == {"0"}


def _scheme(rows, cols, scale, groups=1):
    from neuropress.qscheme import ZpScaleScheme

    return ZpScaleScheme(
        zero_point=torch.full((rows, 1, groups, 1), 8.0),
        scale=torch.full((rows, 1, groups, 1), scale),
        nbits=4,
        calibration_data_shape=[rows, 1, groups, cols // groups],
        qscheme_data_shape=[rows, 1, groups, 1],
    )


def test_a_scheme_without_per_row_scales_is_refused():
    from neuropress.plan import QuantizedWeight

    class PerTensor(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            qw = plan.weight_assignments["attn.o"]
            plan.weight_assignments["attn.o"] = QuantizedWeight(
                codes=torch.full((1, 64 * 64), 8, dtype=torch.uint8),
                scheme=_scheme(1, 64 * 64, 0.01),
                dtype=qw.dtype,
                destination=qw.destination,
            )
            super().refine(block, plan, batches, teacher, device=device, name=name)

    refiner = PerTensor((GSQGroup(("attn.o",), objective="mix"),), GSQConfig(epochs=1))
    runner = BlockQuantizationPipeline(_recipe(), stages=(STAGES[0],), refiner=refiner)
    with pytest.raises(ValueError, match="scales per row"):
        list(runner.run([("b", _Block().eval())], _batches(2)))


def test_a_start_the_packer_refuses_is_judged_at_full_precision(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    judged = []
    evaluate = gsq_refiner.evaluate_codes

    def record(weights, *args, **kwargs):
        judged.append({p: w.detach().clone() for p, w in weights.items()})
        return evaluate(weights, *args, **kwargs)

    monkeypatch.setattr(gsq_refiner, "evaluate_codes", record)

    class Huge(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            qw = plan.weight_assignments["attn.o"]
            scale = qw.scheme.scale.clone()
            scale[0] = 7e4  # beyond what f16 decodes: the packer refuses it
            plan.weight_assignments["attn.o"] = replace(
                qw, scheme=gsq_refiner._with_scale(qw.scheme, scale)
            )
            super().refine(block, plan, batches, teacher, device=device, name=name)

    refiner = Huge(
        (GSQGroup(("attn.o",), objective="mix"),), GSQConfig(epochs=1, batch_size=2)
    )
    runner = BlockQuantizationPipeline(
        _recipe(nbits=4, transform="q4_0"), stages=(STAGES[0],), refiner=refiner
    )
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert torch.isfinite(judged[0]["attn.o"]).all()
    assert math.isfinite(refiner.history[0]["start_loss"])


def test_a_collapsed_tied_alias_is_not_reported_as_kept_float(caplog):
    refiner = GSQRefiner(
        (GSQGroup(("up", "alias", "down")),), GSQConfig(epochs=1, batch_size=2)
    )
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=TIED_STAGES, refiner=refiner
    )
    with caplog.at_level("WARNING", logger="neuropress.gsq_refiner"):
        list(runner.run([("b", _tied_block())], _batches(2)))
    assert refiner.history[0]["targets"] == ("up", "down")
    assert "kept float by the estimator" not in caplog.text


def test_stages_and_groups_can_differ_per_block():
    refiner = GSQRefiner(
        {"first": GROUPS, "*": (GSQGroup(("up", "down")),)},
        GSQConfig(epochs=1, batch_size=2),
    )
    runner = BlockQuantizationPipeline(
        _recipe(), stages={"first": STAGES, "*": (STAGES[1],)}, refiner=refiner
    )
    (first,) = runner.run([("first", _Block().eval())], _batches(2))
    (later,) = runner.run([("later", _Block().eval())], _batches(2))
    assert [h["block"] for h in refiner.history] == ["first", "first", "later"]
    assert first.kept_float == {}
    assert set(later.kept_float) == {"attn.v", "attn.o"}


def test_a_block_no_pattern_matches_is_refused():
    runner = BlockQuantizationPipeline(_recipe(), stages={"first": STAGES})
    with pytest.raises(ValueError, match="no stages pattern matches block 'b'"):
        list(runner.run([("b", _Block().eval())], _batches(2)))
    refiner = GSQRefiner({"first": GROUPS}, GSQConfig(epochs=1))
    runner = BlockQuantizationPipeline(_recipe(), stages=STAGES, refiner=refiner)
    with pytest.raises(ValueError, match="no GSQ groups pattern matches block 'b'"):
        list(runner.run([("b", _Block().eval())], _batches(2)))


def test_a_start_scale_beyond_f16_does_not_spoil_the_fit(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    class Huge(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            qw = plan.weight_assignments["attn.o"]
            scale = qw.scheme.scale.clone()
            scale[0] = 7e4
            plan.weight_assignments["attn.o"] = replace(
                qw, scheme=gsq_refiner._with_scale(qw.scheme, scale)
            )
            super().refine(block, plan, batches, teacher, device=device, name=name)

    refiner = Huge(
        (GSQGroup(("attn.v", "attn.o"), objective="mix"),),
        GSQConfig(epochs=2, batch_size=2),
    )
    runner = BlockQuantizationPipeline(
        _recipe(nbits=4, transform="q4_0"), stages=(STAGES[0],), refiner=refiner
    )
    list(runner.run([("b", _Block().eval())], _batches(2)))
    assert all(math.isfinite(v) for v in refiner.history[0]["train_loss"])


def _scalar(rows, cols, scales, nbits=4):
    from neuropress.qscheme import ZpScaleScheme

    groups = len(scales)
    shape = (rows, 1, groups, 1)
    scale = torch.tensor(scales).reshape(1, 1, groups, 1).expand(shape).clone()
    return ZpScaleScheme(
        zero_point=torch.full(shape, float(2 ** (nbits - 1))),
        scale=scale,
        nbits=nbits,
        calibration_data_shape=[rows, 1, groups, cols // groups],
        qscheme_data_shape=list(shape),
    )


def _adapted_weight(linear, qw):
    from torch_to_nnef.tensor.quant import QTensor

    from neuropress.adapter import WeightAssignmentAdapter
    from neuropress.plan import QuantizationPlan

    model = nn.Sequential(linear)
    plan = QuantizationPlan(weight_assignments={"0": qw})
    WeightAssignmentAdapter().apply(model, plan)
    weight = model[0].weight
    return (weight.decompress() if isinstance(weight, QTensor) else weight), plan


@pytest.mark.parametrize(
    ("scales", "packed"),
    [
        ([0.1234567, 1e-9], True),  # rounded to f16; an underflow ships as zero
        ([0.25, 7e4], False),  # beyond f16: the adapter keeps it float
        ([0.25, -0.5], False),  # negative: refused too
    ],
)
def test_installed_weights_are_what_the_adapter_ships(scales, packed):
    from neuropress.adapter import installed_weight
    from neuropress.plan import QuantizedWeight

    torch.manual_seed(0)
    codes = torch.randint(0, 16, (8, 64), dtype=torch.uint8)
    qw = QuantizedWeight(codes, _scalar(8, 64, scales), torch.float32, "q4_0")
    linear = nn.Linear(64, 8, bias=False)
    weight, ok = installed_weight(qw, "0", linear)
    shipped, plan = _adapted_weight(linear, qw)
    assert ok is packed and ("0" in plan.kept_float) is not packed
    torch.testing.assert_close(weight, shipped.float(), rtol=0, atol=0)


def test_a_mixed_neighbour_is_installed_per_bit_width_as_the_adapter_packs_it():
    from neuropress.adapter import WeightAssignmentAdapter, installed_weight
    from neuropress.plan import QuantizationPlan, QuantizedWeight
    from neuropress.qscheme import QSchemeGroup
    from neuropress.qscheme.group import PanelSpec, TensorSlice

    def panel(start, nbits, scale):
        region = TensorSlice(dim=1, start=start, end=start + 32)
        return PanelSpec(region=region, qscheme=_scalar(8, 32, [scale], nbits))

    torch.manual_seed(1)
    codes = torch.randint(0, 8, (8, 96), dtype=torch.uint8)
    scheme = QSchemeGroup(
        panels=[panel(0, 4, 0.1234567), panel(32, 3, 0.1234567), panel(64, 4, 0.3)]
    )
    # no destination: the adapter packs mixed panels on a linear regardless
    qw = QuantizedWeight(codes, scheme, torch.float32)
    linear = nn.Linear(96, 8, bias=False)
    weight, ok = installed_weight(qw, "0", linear)
    assert ok is False  # no 3-bit packer: that branch ships at full precision
    f16_scale = torch.tensor(0.1234567).half().float()
    expected = (codes[:, :32].float() - 8) * f16_scale
    torch.testing.assert_close(weight[:, :32], expected, rtol=0, atol=0)
    torch.testing.assert_close(weight[:, 32:64], qw.dequantize()[:, 32:64])
    model = nn.Sequential(linear)
    WeightAssignmentAdapter().apply(
        model, QuantizationPlan(weight_assignments={"0": qw})
    )
    x = torch.randn(3, 96)
    torch.testing.assert_close(model(x), x @ weight.t(), rtol=1e-5, atol=1e-5)


def test_fitted_codes_the_packer_refuses_are_never_kept(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    install = gsq_refiner.installed_weight
    calls = []

    def refuse_the_fit(qw, name, module):
        # the start is packed once for the stage, so every call is a fit
        calls.append(name)
        weight, _ = install(qw, name, module)
        return weight, False

    monkeypatch.setattr(gsq_refiner, "installed_weight", refuse_the_fit)
    refiner = GSQRefiner(
        (GSQGroup(("attn.o",), objective="mix"),),
        GSQConfig(epochs=1, batch_size=2),
        keep_better=False,
    )
    runner = BlockQuantizationPipeline(_recipe(), stages=(STAGES[0],), refiner=refiner)
    list(runner.run([("b", _Block().eval())], _batches(2)))
    (record,) = refiner.history
    assert calls and record["kept"] is False and record["fitted_loss"] == math.inf
    assert math.isfinite(record["start_loss"])


def test_the_refiner_teacher_runs_through_the_inference_view():
    def view(block):
        copy = deepcopy(block)
        copy.is_view = True
        return copy

    seen = []

    class Spy(GSQRefiner):
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            seen.append((getattr(block, "is_view", False), teacher()))
            super().refine(block, plan, batches, teacher, device=device, name=name)

    refiner = Spy((GSQGroup(("attn.o",), objective="mix"),), GSQConfig(epochs=1))
    runner = BlockQuantizationPipeline(
        _recipe(), stages=(STAGES[0],), refiner=refiner, inference_model=view
    )
    list(runner.run([("b", _Block().eval())], _batches(2)))
    ((student_is_view, reference),) = seen
    assert student_is_view and getattr(reference, "is_view", False)


def test_a_block_mapped_to_no_stages_stays_float():
    runner = BlockQuantizationPipeline(_recipe(), stages={"first": (), "*": STAGES})
    block = _Block().eval()
    weight = block.up.weight.detach().clone()
    (result,) = runner.run([("first", block)], _batches(2))
    assert set(result.kept_float) == {"attn.v", "attn.o", "up", "down"}
    assert torch.equal(result.model.up.weight, weight)


def test_a_block_mapped_to_no_stages_stays_float_under_a_refiner():
    refiner = GSQRefiner(GROUPS, GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(
        _recipe(), stages={"first": (), "*": STAGES}, refiner=refiner
    )
    (result,) = runner.run([("first", _Block().eval())], _batches(2))
    assert set(result.kept_float) == {"attn.v", "attn.o", "up", "down"}
    assert refiner.history == []


def _refined_with(refiner, change, after=None):
    """Run *refiner* on the tied block, *change* editing each plan first.

    *after* undoes, before the stage check, keys *change* added outside it.
    """
    refine = refiner.refine
    plans = []

    def spy(block, plan, *args, **kwargs):
        change(plan)
        refine(block, plan, *args, **kwargs)
        plans.append(plan)
        if after is not None:
            after(plan)

    refiner.refine = spy
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=TIED_STAGES, refiner=refiner
    )
    list(runner.run([("b", _tied_block())], _batches(2)))
    return plans


def test_a_tied_path_with_its_own_entry_keeps_it():
    from dataclasses import replace

    refiner = GSQRefiner(
        (GSQGroup(("up", "down")),),
        GSQConfig(epochs=1, batch_size=2),
        keep_better=False,
    )
    own = {}

    def split(plan):
        # the adapter gives a tied path with an entry of its own its own tensor
        own["alias"] = plan.weight_assignments["alias"] = replace(
            plan.weight_assignments["alias"]
        )

    (plan,) = _refined_with(refiner, split)
    assert refiner.history[0]["kept"] is True
    assert plan.weight_assignments["alias"] is own["alias"]
    assert plan.weight_assignments["up"] is not own["alias"]


def test_a_block_with_no_groups_takes_no_float_copy(monkeypatch):
    import copy

    import neuropress.block_pipeline as block_pipeline

    copies = []
    deepcopy = copy.deepcopy

    def counting(obj, *args, **kwargs):
        if isinstance(obj, nn.Module):
            copies.append(obj)
        return deepcopy(obj, *args, **kwargs)

    monkeypatch.setattr(block_pipeline.copy, "deepcopy", counting)
    refiner = GSQRefiner({"b": ()}, GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=(STAGES[0],), refiner=refiner
    )
    list(runner.run([("b", _Block())], _batches(2)))
    assert copies == []
    assert refiner.history == []


def test_the_statistics_are_freed_before_the_refiner_runs(monkeypatch):
    import gc
    import weakref

    import neuropress.pipeline as pipeline

    made = []

    class Tracked(pipeline.StatisticsRegistry):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(weakref.ref(self))

    monkeypatch.setattr(pipeline, "StatisticsRegistry", Tracked)
    refiner = GSQRefiner(GROUPS, GSQConfig(epochs=1, batch_size=2))
    alive = []
    refine = refiner.refine

    def spy(*args, **kwargs):
        gc.collect()
        alive.append([r for r in made if r() is not None])
        refine(*args, **kwargs)

    refiner.refine = spy
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=STAGES, refiner=refiner
    )
    list(runner.run([("b", _Block())], _batches(2)))
    assert len(alive) == len(STAGES)
    assert all(not stage for stage in alive)


def _entry(destination=None):
    from neuropress.plan import QuantizedWeight

    codes = torch.randint(0, 16, (64, 64), dtype=torch.uint8)
    return QuantizedWeight(
        codes, _scalar(64, 64, [0.1, 0.2]), torch.float32, destination
    )


def test_an_entry_installing_nothing_ties_only_shared_weights():
    from neuropress.gsq_refiner import _tied_paths
    from neuropress.plan import QuantizationPlan

    block = _Block()
    nothing = _entry(destination=lambda weight, name: None)
    plan = QuantizationPlan(weight_assignments={"attn.v": nothing, "attn.o": nothing})
    # each module keeps its own float weight, so they are not one weight
    assert _tied_paths(block, plan) == {"attn.v": "attn.v", "attn.o": "attn.o"}
    shared = _entry()
    plan = QuantizationPlan(weight_assignments={"attn.v": shared, "attn.o": shared})
    assert _tied_paths(block, plan) == {"attn.v": "attn.v", "attn.o": "attn.v"}


def test_a_module_under_two_names_with_two_entries_is_refused():
    from neuropress.adapter import WeightAssignmentAdapter
    from neuropress.gsq_refiner import _tied_paths
    from neuropress.plan import QuantizationPlan

    block = _Block()
    block.other = block.attn.v  # one module, two names
    plan = QuantizationPlan(weight_assignments={"attn.v": _entry(), "other": _entry()})
    with pytest.raises(ValueError, match="takes one entry"):
        _tied_paths(block, plan)
    with pytest.raises(ValueError, match="takes one entry"):
        WeightAssignmentAdapter().apply(block, plan)
    one = _entry()
    plan = QuantizationPlan(weight_assignments={"attn.v": one, "other": one})
    assert _tied_paths(block, plan) == {"attn.v": "attn.v", "other": "attn.v"}


def test_a_refiner_assigning_outside_the_stage_is_refused():
    class Eager:
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            plan.weight_assignments["down"] = next(
                iter(plan.weight_assignments.values())
            )

        def __repr__(self):
            return "Eager()"

    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=STAGES, refiner=Eager()
    )
    with pytest.raises(ValueError, match="Refiner assignments escape"):
        list(runner.run([("b", _Block())], _batches(2)))


def test_a_block_checkpoint_depends_only_on_its_own_groups():
    from neuropress.block_pipeline import _refiner_fingerprint

    def key(groups, name):
        return _refiner_fingerprint(GSQRefiner(groups, GSQConfig(epochs=1)), name)

    before = {"layers.0": (), "*": GROUPS}
    after = {"layers.0": (GSQGroup(("up",)),), "*": GROUPS}
    assert key(before, "layers.1") == key(after, "layers.1")
    assert key(before, "layers.0") != key(after, "layers.0")
    # every other setting still enters it
    assert _refiner_fingerprint(
        GSQRefiner(GROUPS, GSQConfig(epochs=1)), "b"
    ) != _refiner_fingerprint(GSQRefiner(GROUPS, GSQConfig(epochs=2)), "b")
    assert _refiner_fingerprint(
        GSQRefiner(GROUPS, keep_better=True), "b"
    ) != _refiner_fingerprint(GSQRefiner(GROUPS, keep_better=False), "b")


def test_restoring_placement_keeps_a_packed_weight_packed():
    from torch_to_nnef.tensor.quant import QTensor

    from neuropress.adapter import WeightAssignmentAdapter
    from neuropress.calibration.probe import StatisticsRegistry
    from neuropress.estimator_configs import MinMaxZpWeightEstimatorConfig
    from neuropress.gsq_refiner import _restore

    model = nn.Module()
    model.embed = nn.Embedding(16, 64)
    estimator = MinMaxZpWeightEstimatorConfig(
        nbits=4, group_size=32, weight_transform="q4_0_packed"
    ).build()
    estimator.prepare(model)
    registry = StatisticsRegistry()
    registry.register_requests(estimator.declare_statistics())
    registry.collect(model, [])
    WeightAssignmentAdapter().apply(model, estimator.estimate(None, registry, None))
    packed = model.embed.weight
    assert isinstance(packed, QTensor)
    # a home on another device (meta: no GPU needed): the move goes through
    # QTensor.to and its .data setter, as nn.Module.to does
    _restore(model, {"embed.weight": torch.device("meta")})
    assert model.embed.weight is packed and isinstance(packed, QTensor)


def test_one_mixed_entry_on_a_linear_and_an_embedding_is_not_one_weight():
    from neuropress.gsq_refiner import _tied_paths
    from neuropress.plan import QuantizationPlan, QuantizedWeight
    from neuropress.qscheme.group import PanelSpec, QSchemeGroup, TensorSlice

    def panel(start, scale):
        region = TensorSlice(dim=1, start=start, end=start + 32)
        return PanelSpec(region=region, qscheme=_scalar(16, 32, [scale], 4))

    scheme = QSchemeGroup(panels=[panel(0, 0.1), panel(32, 0.2)])
    codes = torch.randint(0, 16, (16, 64), dtype=torch.uint8)
    entry = QuantizedWeight(codes, scheme, torch.float32)
    block = nn.Module()
    block.head = nn.Linear(64, 16, bias=False)
    block.embed = nn.Embedding(16, 64)
    block.head2 = nn.Linear(64, 16, bias=False)
    plan = QuantizationPlan(
        weight_assignments={"head": entry, "embed": entry, "head2": entry}
    )
    # the linears are split alike; the embedding is converted to one tensor
    assert _tied_paths(block, plan) == {
        "head": "head",
        "embed": "embed",
        "head2": "head",
    }


def test_a_keyword_only_fingerprint_is_called_without_the_name():
    from neuropress.block_pipeline import _refiner_fingerprint

    class Keyword:
        def fingerprint(self, *, short=False):
            return "keyword"

    class Positional:
        def fingerprint(self, name):
            return f"block {name}"

    class Optional:
        def fingerprint(self, verbose=False):
            return "long" if verbose else "short"

    class Named:
        def fingerprint(self, *, name):
            return f"named {name}"

    class Starred:
        def fingerprint(self, *name):
            return f"starred {name}"

    assert _refiner_fingerprint(Named(), "b") == "named b"
    assert _refiner_fingerprint(Starred(), "b") == "starred ()"

    assert _refiner_fingerprint(Keyword(), "b") == "keyword"
    assert _refiner_fingerprint(Positional(), "b") == "block b"
    assert _refiner_fingerprint(Optional(), "b") == "short"


def test_a_block_no_groups_pattern_matches_checkpoints_when_it_runs_no_stages(
    tmp_path,
):
    runner = BlockQuantizationPipeline(
        _recipe(),
        input_source="sequential",
        stages={"embed": (), "layers.*": STAGES},
        refiner=GSQRefiner({"layers.*": GROUPS}),
        checkpoint_dir=tmp_path,
        run_id="r",
    )
    (result,) = runner.run([("embed", _Block())], _batches(2))
    assert set(result.kept_float) == {"attn.v", "attn.o", "up", "down"}


def test_a_kept_fit_releases_what_its_old_entry_packed_to():
    refiner = GSQRefiner(GROUPS, GSQConfig(epochs=1, batch_size=2), keep_better=False)
    fit = refiner._fit
    leftovers = []

    def spy(block, plan, *args):
        fit(block, plan, *args)
        memo = args[-1]
        current = list(plan.weight_assignments.values())
        leftovers.extend(
            e for e, _ in memo.values() if not any(e is c for c in current)
        )

    refiner._fit = spy
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=STAGES, refiner=refiner
    )
    list(runner.run([("b", _Block())], _batches(2)))
    assert all(r["kept"] for r in refiner.history) and leftovers == []


def test_a_refiner_without_stages_stays_inside_the_estimator_selection():
    class Eager:
        def refine(self, block, plan, batches, teacher, *, device, name=""):
            plan.weight_assignments["not.selected"] = next(
                iter(plan.weight_assignments.values())
            )

        def __repr__(self):
            return "Eager()"

    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", refiner=Eager()
    )
    with pytest.raises(ValueError, match="Refiner assignments escape"):
        list(runner.run([("b", _Block())], _batches(2)))


def test_a_refiner_without_stages_keeps_the_estimator_activations(monkeypatch):
    estimator_type = type(_recipe().build().param_estimator)
    estimate = estimator_type.estimate

    def with_activations(self, *args, **kwargs):
        plan = estimate(self, *args, **kwargs)
        plan.activation_assignments["act"] = torch.zeros(1)
        return plan

    monkeypatch.setattr(estimator_type, "estimate", with_activations)
    refiner = GSQRefiner(GROUPS, GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", refiner=refiner
    )
    list(runner.run([("b", _Block())], _batches(2)))
    assert len(refiner.history) == len(GROUPS)


def test_a_refiner_adding_an_activation_is_refused():
    from neuropress.pipeline import _check_stage
    from neuropress.plan import QuantizationPlan

    plan = QuantizationPlan(activation_assignments={"act": torch.zeros(1)})
    _check_stage(plan, set(), "Refiner", {"act"})
    plan.activation_assignments["new"] = torch.zeros(1)
    with pytest.raises(ValueError, match="Refiner assignments escape"):
        _check_stage(plan, set(), "Refiner", {"act"})


def test_a_stale_module_map_is_refused_rather_than_recorded():
    from neuropress.transforms.split_mixed_linear import module_places, replace_module

    block = _Block()
    places = module_places(block)
    block.up = nn.Linear(64, 128, bias=False)  # changed after the walk
    with pytest.raises(ValueError, match="not in the module map"):
        replace_module(block, "up", nn.Identity(), places)


def test_a_non_string_objective_is_refused_by_form():
    with pytest.raises(ValueError, match="objective is a module path"):
        GSQGroup(("up",), objective=None)


def test_a_stage_with_nothing_to_fit_packs_nothing(monkeypatch):
    import neuropress.gsq_refiner as gsq_refiner

    calls = []
    install = gsq_refiner.installed

    def counting(weight, name, module):
        calls.append((weight, name))
        return install(weight, name, module)

    monkeypatch.setattr(gsq_refiner, "installed", counting)
    # the first stage plans no group target; the second fits one
    refiner = GSQRefiner((GSQGroup(("up", "down")),), GSQConfig(epochs=1, batch_size=2))
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=STAGES, refiner=refiner
    )
    list(runner.run([("b", _Block())], _batches(2)))
    assert sorted(a[1] for a in calls) == ["down", "up"]


def test_a_refiner_that_declined_the_teacher_is_told_so():
    class Greedy:
        def needs_teacher(self, name):
            return False

        def refine(self, block, plan, batches, teacher, *, device, name=""):
            teacher()

        def __repr__(self):
            return "Greedy()"

    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=(STAGES[0],), refiner=Greedy()
    )
    with pytest.raises(ValueError, match="needs_teacher returned False"):
        list(runner.run([("b", _Block())], _batches(2)))


def test_untied_paths_sharing_an_entry_are_fitted_as_one():
    refiner = GSQRefiner(
        (GSQGroup(("attn.v",), objective="mix"),),
        GSQConfig(epochs=1, batch_size=2),
        keep_better=False,
    )

    def share(plan):
        # the adapter installs one tensor for both: they ship the same codes
        plan.weight_assignments["attn.o"] = plan.weight_assignments["attn.v"]

    (plan,) = _refined_with(refiner, share)
    assert refiner.history[0]["kept"] is True
    assert plan.weight_assignments["attn.o"] is plan.weight_assignments["attn.v"]


def test_plan_keys_that_are_not_modules_are_skipped():
    refiner = GSQRefiner(
        (GSQGroup(("up", "down")),),
        GSQConfig(epochs=1, batch_size=2),
        keep_better=False,
    )

    def extra(plan):
        plan.weight_assignments["absent"] = plan.weight_assignments["down"]

    _refined_with(
        refiner, extra, after=lambda plan: plan.weight_assignments.pop("absent")
    )
    assert refiner.history[0]["kept"] is True


def test_an_entry_the_adapter_installs_nothing_for_keeps_the_module_weight():
    from neuropress.adapter import installed_weight
    from neuropress.plan import QuantizedWeight

    qw = QuantizedWeight(
        torch.zeros(8, 64, dtype=torch.uint8),
        _scalar(8, 64, [0.5, 0.5]),
        torch.float32,
        lambda weight, name: None,
    )
    linear = nn.Linear(64, 8, bias=False)
    weight, packed = installed_weight(qw, "0", linear)
    shipped, _ = _adapted_weight(linear, qw)
    assert packed and torch.equal(weight, shipped)


def test_stages_given_as_a_generator_are_kept():
    runner = BlockQuantizationPipeline(_recipe(), stages=(s for s in STAGES))
    assert runner.stages == STAGES


def test_gsq_groups_given_as_generators_are_kept():
    groups = (GSQGroup(("up", "down")),)
    refiner = GSQRefiner(g for g in groups)
    assert refiner._groups("layers.0") == groups
    assert "generator" not in repr(refiner)
    per_block = GSQRefiner({"layers.*": (g for g in groups)})
    assert per_block._groups("layers.0") == groups
    assert "generator" not in repr(per_block)
    assert GSQGroup(p for p in ("up", "down")).targets == ("up", "down")


def test_a_module_under_two_names_keeps_its_parameter_through_the_fit():
    refiner = GSQRefiner((GSQGroup(("up", "down")),), GSQConfig(epochs=1, batch_size=2))
    refine = refiner.refine
    kept = []

    def spy(block, plan, *args, **kwargs):
        if "down" in plan.weight_assignments:
            plan.weight_assignments["other"] = plan.weight_assignments["down"]
        before = block.down.weight
        refine(block, plan, *args, **kwargs)
        kept.append(block.down.weight is before)
        plan.weight_assignments.pop("other", None)  # outside the stage

    refiner.refine = spy
    block = _Block()
    block.other = block.down  # one module, two names
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=STAGES, refiner=refiner
    )
    list(runner.run([("b", block)], _batches(2)))
    assert refiner.history and kept and all(kept)


class _Lowered(nn.Module):
    """An adapted module without a ``weight``, as a lowering may install."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x)


def test_a_target_adapted_by_an_earlier_stage_needs_no_weight():
    refiner = GSQRefiner(GROUPS, GSQConfig(epochs=1, batch_size=2))
    refine = refiner.refine

    def spy(block, plan, *args, **kwargs):
        if "up" in plan.weight_assignments:  # second stage: lower the first
            block.attn["v"] = _Lowered(block.attn["v"])
        refine(block, plan, *args, **kwargs)

    refiner.refine = spy
    runner = BlockQuantizationPipeline(
        _recipe(), input_source="sequential", stages=STAGES, refiner=refiner
    )
    list(runner.run([("b", _Block())], _batches(2)))
    assert len(refiner.history) == 2


def test_a_module_under_two_names_is_found_under_either():
    block = _Block()
    block.other = block.up  # one module, two names
    refiner = GSQRefiner((GSQGroup(("other", "down")),))
    refiner._check_paths(block, refiner.groups)


def test_a_target_without_a_weight_is_refused_by_name():
    refiner = GSQRefiner((GSQGroup(("mix",)),))
    with pytest.raises(ValueError, match="'mix' has no weight"):
        refiner._check_paths(_Block(), refiner.groups)
