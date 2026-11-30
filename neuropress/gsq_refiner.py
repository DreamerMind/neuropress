"""GSQ refinement of a block's scalar plan, for :class:`BlockQuantizationPipeline`.

:class:`GSQRefiner` is a block refiner: the pipeline calls it for each stage
after the estimator (GPTQ, say) has planned the stage's weights and before the
adapter applies them. It replaces the planned codes and scales of some of the
stage's weights by those GSQ (:mod:`neuropress.methods.gsq`) finds when it
optimizes them jointly to reproduce the output of the float block, or of one
of its submodules, on the student stream. The plan keeps its scheme and
destination format, so the result stores, exports and runs like any GPTQ plan.

The paper's schedule for a Llama-style block, with stages
``(q, k, v, o) -> (gate, up, down)``::

    GSQRefiner(
        groups=(
            GSQGroup(("self_attn.v_proj", "self_attn.o_proj"), objective="self_attn"),
            GSQGroup(("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")),
        )
    )

``q_proj`` and ``k_proj`` keep their GPTQ codes. ``v`` and ``o`` are fitted to
the attention output with the quantized ``q`` and ``k`` in place, and the MLP
to the block output with the quantized attention in place. Matching
``self_attn`` rather than the residual sum gives the same differences, as the
residual is common to both sides.
"""

from __future__ import annotations

import logging
import math
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import nn
from torch.func import functional_call
from torch_to_nnef.tensor.quant import QTensor

from .block_pipeline import for_block
from .calibration.batches import call_batch, move_batch
from .methods.gsq import (
    GSQConfig,
    GumbelCodes,
    candidate_mode,
    evaluate_codes,
    fit_gumbel_codes,
)
from .plan import QuantizationPlan, QuantizedWeight
from .qscheme import QSchemeGroup, ZpScaleScheme

LOGGER = logging.getLogger(__name__)

_F16_MAX = float(torch.finfo(torch.float16).max)


@dataclass(frozen=True)
class GSQGroup:
    """Weights optimized together, and the output they must reproduce.

    Attributes:
        targets: Module paths in the block, each planned with a scalar
            :class:`QuantizedWeight` in the same pipeline stage.
        objective: Path of the submodule whose output is matched; ``""`` is
            the block itself. The forward stops at that submodule.
    """

    targets: tuple[str, ...]
    objective: str = ""


class _Stop(Exception):
    def __init__(self, output: Any) -> None:
        self.output = output


def _primary(output: Any) -> torch.Tensor:
    """The tensor a module output stands for: itself, or its first element."""
    while not isinstance(output, torch.Tensor):
        if isinstance(output, Mapping):
            output = next(iter(output.values()))
        elif isinstance(output, list | tuple):
            output = output[0]
        else:
            raise TypeError(f"cannot match a module output of type {type(output)}")
    return output


def _call(model: nn.Module, params: Mapping[str, torch.Tensor], batch: Any) -> Any:
    if not params:
        return call_batch(model, batch)
    if isinstance(batch, dict):
        return functional_call(model, params, (), batch)
    if isinstance(batch, list | tuple):
        return functional_call(model, params, tuple(batch))
    return functional_call(model, params, (batch,))


def _objective_output(
    model: nn.Module, objective: str, params: Mapping[str, torch.Tensor], batch: Any
) -> torch.Tensor:
    if not objective:
        return _primary(_call(model, params, batch))

    def stop(_module, _args, output):
        raise _Stop(output)

    handle = model.get_submodule(objective).register_forward_hook(stop)
    try:
        _call(model, params, batch)
    except _Stop as found:
        return _primary(found.output)
    finally:
        handle.remove()
    raise RuntimeError(f"the forward never reached {objective!r}")


def _scalar_parts(
    qw: QuantizedWeight,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """``(levels, scale [rows, groups], qmin, qmax, zero_point)`` of a plain scalar plan."""
    scheme = qw.scheme
    if not isinstance(scheme, ZpScaleScheme) or qw.transposed:
        raise ValueError("GSQ refines plain ZpScaleScheme weights only")
    shape = list(scheme.calibration_data_shape)
    if len(shape) != 4 or shape[1] != 1:
        raise ValueError(f"unsupported scheme layout {shape}")
    zero = torch.unique(scheme.zero_point)
    if zero.numel() != 1 or not float(zero).is_integer():
        raise ValueError("GSQ needs one integer zero point (a symmetric scheme)")
    zp = int(zero)
    rows = shape[0]
    levels = qw.codes.reshape(rows, -1).to(torch.int32) - zp
    scale = scheme.scale.reshape(rows, shape[2])
    return levels, scale, -zp, scheme.maxq - zp, zp


def _dense(assignment: Any) -> torch.Tensor:
    """The weight a plan entry gives the adapted module, as a plain tensor.

    Scalar plans dequantize; VQ and packed trellis plans are torch_to_nnef
    QTensors and decompress; a plain tensor is the replacement weight itself.
    """
    if isinstance(assignment, QuantizedWeight):
        if _stores_f16(assignment):
            assignment = replace(
                assignment, scheme=_installed_scheme(assignment.scheme)
            )
        return assignment.dequantize()
    if isinstance(assignment, QTensor):
        return assignment.decompress()
    return assignment


def _installed_scheme(scheme: Any) -> Any:
    """A packed plan's *scheme* as the adapter installs it.

    The GPTQ grid may hold f32 scales the export rounds to f16. What the
    packer refuses stays at full precision instead (the adapter keeps it
    float): the whole weight, or for a mixed one each bit width's branch, as
    the adapter packs the panels of one bit width together.
    """
    if isinstance(scheme, QSchemeGroup):
        refused = {
            getattr(p.qscheme, "nbits", None)
            for p in scheme.panels
            if not _packable(p.qscheme)
        }
        panels = [
            panel
            if getattr(panel.qscheme, "nbits", None) in refused
            else panel.model_copy(update={"qscheme": _f16_scheme(panel.qscheme)})
            for panel in scheme.panels
        ]
        return scheme.model_copy(update={"panels": panels})
    return _f16_scheme(scheme) if _packable(scheme) else scheme


def _f16_scheme(scheme: Any) -> Any:
    """*scheme* as its packed export decodes (every panel's, for a mixed one).

    Scales round to f16; groups whose scale underflows decode to zero.
    """
    if isinstance(scheme, ZpScaleScheme):
        scale = scheme.scale.to(torch.float16).to(scheme.scale.dtype)
        return _with_scale(scheme, scale)
    if isinstance(scheme, QSchemeGroup):
        panels = [
            panel.model_copy(update={"qscheme": _f16_scheme(panel.qscheme)})
            for panel in scheme.panels
        ]
        return scheme.model_copy(update={"panels": panels})
    return scheme


def _packable(scheme: Any) -> bool:
    """Whether the packer stores *scheme* (every panel's, for a mixed one).

    It refuses scales that are negative or beyond the f16 range, and those
    whose farthest code from the zero point would decode beyond it.
    """
    if isinstance(scheme, ZpScaleScheme):
        scale = scheme.scale.to(torch.float16).float()
        zero = scheme.zero_point.float()
        steps = torch.maximum(zero.abs(), (scheme.maxq - zero).abs())
        return bool(
            (torch.isfinite(scale) & (scale >= 0) & (scale * steps <= _F16_MAX)).all()
        )
    if isinstance(scheme, QSchemeGroup):
        return all(_packable(panel.qscheme) for panel in scheme.panels)
    return True


def _stores_f16(qw: QuantizedWeight) -> bool:
    """Whether *qw*'s destination stores f16 scales (every packed format)."""
    return isinstance(qw.destination, str) and qw.destination != "identity"


def _stored_scale(scale: torch.Tensor, qw: QuantizedWeight) -> torch.Tensor:
    """*scale* as the plan should hold it for *qw*'s export, in the scheme's dtype.

    Packed formats keep f16 scales, so a scale is rounded to f16, except one
    that underflows: it keeps its value below the f16 range, so the packer
    stores its group as zero, as it does for GPTQ plans (the group is judged
    at zero, see :func:`_shipped_scale`). The min-max estimator lifts such
    scales to the smallest f16 itself; GSQ refines GPTQ codes. One beyond the
    f16 range becomes the largest f16, so a fit can start from it rather than
    from inf (it is still judged refused, see :func:`_shipped_scale`).
    """
    dtype = qw.scheme.scale.dtype
    if not _stores_f16(qw):
        return scale.to(dtype)
    rounded = scale.to(torch.float16).to(scale.dtype).clamp(-_F16_MAX, _F16_MAX)
    return torch.where(rounded == 0, scale, rounded).to(dtype)


def _shipped_scale(
    scale: torch.Tensor, qw: QuantizedWeight, max_steps: int
) -> torch.Tensor:
    """The scale that gives *qw*'s exported weights, for judging a fit.

    The packer stores the groups whose f16 scale underflows as exact zeros
    (codes at the zero point), so they are judged at scale zero. It refuses
    a negative scale, one beyond the f16 range, or one whose farthest level
    from the zero point (*max_steps* away) would decode beyond it; such a
    scale becomes inf, so the loss is not finite and a fit that needs it is
    never kept.
    """
    if not _stores_f16(qw):
        return scale.to(qw.scheme.scale.dtype)
    rounded = scale.to(torch.float16).float()
    refused = (
        ~torch.isfinite(rounded) | (rounded < 0) | (rounded * max_steps > _F16_MAX)
    )
    return rounded.masked_fill(refused, math.inf).to(qw.scheme.scale.dtype)


def _tied_paths(block: nn.Module, paths: Any) -> dict[str, str]:
    """Each of *paths*, mapped to the first of them that shares its weight.

    Estimators give a tied alias its target's plan entry; a functional call
    takes one value per tied weight, and the fitted entry goes to every path.
    """
    first: dict[int, str] = {}
    return {
        path: first.setdefault(id(block.get_submodule(path).weight), path)
        for path in paths
    }


def _placement(block: nn.Module) -> dict[str, torch.device]:
    """The device of each parameter and buffer, by name."""
    # every name of a shared tensor: block.to() gives each owner its own copy
    tensors = [
        *block.named_parameters(remove_duplicate=False),
        *block.named_buffers(remove_duplicate=False),
    ]
    return {name: t.device for name, t in tensors}


def _restore(block: nn.Module, placement: dict[str, torch.device]) -> None:
    """Put each parameter and buffer back on the device *placement* records."""
    for module_name, module in block.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for store in (module._parameters, module._buffers):
            for key, tensor in store.items():
                device = placement.get(prefix + key)
                if tensor is None or device is None or tensor.device == device:
                    continue
                if isinstance(tensor, nn.Parameter):
                    tensor.data = tensor.data.to(device)
                else:
                    store[key] = tensor.to(device)


def _write_back(qw: QuantizedWeight, codes: GumbelCodes, zp: int) -> QuantizedWeight:
    scheme = qw.scheme
    assert isinstance(scheme, ZpScaleScheme)
    new_codes = (codes.hard_levels() + zp).to(torch.uint8).reshape(qw.codes.shape)
    scale = codes.scale.detach().reshape(scheme.scale.shape)
    new_scheme = _with_scale(scheme, scale)
    return replace(qw, codes=new_codes.to(qw.codes.device), scheme=new_scheme)


def _with_scale(scheme: ZpScaleScheme, scale: torch.Tensor) -> ZpScaleScheme:
    """*scheme* with *scale*, on the scheme's device and in its dtype."""
    return ZpScaleScheme(
        zero_point=scheme.zero_point,
        scale=scale.to(device=scheme.scale.device, dtype=scheme.scale.dtype),
        nbits=scheme.nbits,
        calibration_data_shape=list(scheme.calibration_data_shape),
        qscheme_data_shape=list(scheme.qscheme_data_shape),
    )


@dataclass
class GSQRefiner:
    """Block refiner running GSQ on groups of planned scalar weights.

    Args:
        groups: Weight groups, each optimized in the pipeline stage that plans
            all its targets. Planned weights outside every group keep their
            codes, and are used quantized while the stage's groups are fitted.
            For models whose blocks differ, a mapping from block-name patterns
            (``fnmatch``, first match wins) to each block's groups; a block no
            pattern matches is refused, and ``()`` fits nothing in a block.
        config: GSQ optimization settings.
        keep_better: Keep the starting codes of a group whose fitted codes do
            not lower the objective on the calibration batches.
        cache_device: Where the calibration inputs and the float outputs wait
            during a fit. ``None`` keeps both on the forward device, so a step
            moves nothing (about 4 GB for a Llama-8B MLP group at 128 x 2048
            tokens); ``"cpu"`` holds them on the host and moves one batch per
            loss evaluation.

    ``history`` collects one record per fitted group: its targets, the loss of
    the starting codes, the loss of the fitted codes and whether they were kept.

    Outside :class:`BlockQuantizationPipeline`, call ``start(name)`` before a
    block's stages and ``finish(name)`` after them: ``finish`` reports groups no
    stage planned and frees what the block recorded.
    """

    groups: tuple[GSQGroup, ...] | Mapping[str, tuple[GSQGroup, ...]]
    config: GSQConfig = field(default_factory=GSQConfig)
    keep_better: bool = True
    # Placement only: left out of the repr, which fingerprints checkpoints.
    cache_device: str | None = field(default=None, repr=False)
    history: list[dict[str, Any]] = field(
        default_factory=list, repr=False, compare=False
    )
    # Per block: indices of the groups some stage planned (or kept float).
    _handled: dict[str, set[int]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        choices = (
            self.groups.values() if isinstance(self.groups, Mapping) else [self.groups]
        )
        for groups in choices:
            seen: set[str] = set()
            for group in groups:
                if isinstance(group.targets, str):
                    raise ValueError(
                        "GSQGroup targets is a tuple of module paths "
                        f"(GSQGroup(({group.targets!r},))), not a path"
                    )
                if not group.targets or seen & set(group.targets):
                    raise ValueError("GSQ groups need distinct, nonempty targets")
                seen.update(group.targets)

    def _groups(self, name: str) -> tuple[GSQGroup, ...]:
        """The groups of block *name*."""
        return tuple(for_block(self.groups, name, "GSQ groups"))

    def _check_paths(self, block: nn.Module, groups: tuple[GSQGroup, ...]) -> None:
        """Fail on a group path the block does not have, rather than skip it."""
        modules = dict(block.named_modules())
        for group in groups:
            for path in (*group.targets, group.objective):
                if path not in modules:
                    raise ValueError(f"GSQ group path {path!r} is not in the block")

    def refine(
        self,
        block: nn.Module,
        plan: QuantizationPlan,
        batches: list[Any],
        teacher: Callable[[], nn.Module],
        *,
        device: torch.device,
        name: str = "",
    ) -> None:
        """Refine *plan* in place for the groups whose targets it plans.

        Args:
            block: The block, with float weights for the planned targets.
            plan: The stage's plan.
            batches: Student-stream input batches (host tensors).
            teacher: Returns the frozen float block, placed on *device*.
            device: Forward device.
            name: Block name, for logs and ``history``.
        """
        block_groups = self._groups(name)
        self._check_paths(block, block_groups)
        planned = set(plan.weight_assignments)
        tied = _tied_paths(block, plan.weight_assignments)
        fitted_by: dict[str, tuple[str, ...]] = {}
        # Targets the estimator kept float stay float; the rest of the group
        # is still fitted around them.
        handled = planned | set(plan.kept_float)
        groups = []
        done = self._handled.setdefault(name, set())
        for index, group in enumerate(block_groups):
            # one target per tied weight: the first the group lists
            by_weight: dict[str, str] = {}
            for t in group.targets:
                if t in planned:
                    by_weight.setdefault(tied[t], t)
            targets = tuple(by_weight.values())
            for t in targets:
                other = fitted_by.setdefault(tied[t], group.targets)
                if other != group.targets:
                    raise ValueError(
                        f"GSQ groups {other} and {group.targets} share the tied "
                        f"weight of {t}; put the tied paths in one group"
                    )
            if set(group.targets) & handled:
                # planned or kept float here; float members of a group are
                # spread over stages only if all of them are float
                done.add(index)
            if not targets:
                continue
            if not set(group.targets) <= handled:
                raise ValueError(
                    f"a GSQ group spans pipeline stages, or has a target in no "
                    f"stage: {group.targets}"
                )
            if set(group.targets) - planned:
                LOGGER.warning(
                    "GSQ %s: %s kept float by the estimator, fitting %s only",
                    name,
                    sorted(set(group.targets) - planned),
                    targets,
                )
            groups.append((index, replace(group, targets=targets)))
        if not groups:
            return
        home = _placement(block)
        block.to(device)
        frozen = {p: p.requires_grad for p in block.parameters()}
        for p in frozen:
            p.requires_grad_(False)
        try:
            for index, group in groups:
                self._fit(
                    block, plan, batches, teacher, group, device, name, index, tied
                )
        finally:
            for p, flag in frozen.items():
                p.requires_grad_(flag)
            _restore(block, home)

    def start(self, name: str) -> None:
        """Forget what an earlier, failed run of block *name* planned."""
        self._handled[name] = set()

    def finish(self, name: str) -> None:
        """Refuse groups none of the block's stages planned.

        Called by the block pipeline after the block's last stage. A group
        left out of every stage would otherwise keep its GPTQ codes silently.
        """
        done = self._handled.pop(name, set())
        missing = [g.targets for i, g in enumerate(self._groups(name)) if i not in done]
        if missing:
            raise ValueError(
                f"GSQ {name}: no stage planned the groups {missing}; add their "
                "targets to a stage or drop the groups"
            )

    def _fixed_weights(
        self,
        block: nn.Module,
        plan: QuantizationPlan,
        exclude: set[str],
        device,
        tied: Mapping[str, str],
    ) -> dict[str, torch.Tensor]:
        """Planned weights outside *exclude*, as the adapter will install them.

        One value per tied weight (under its first path); a weight tied to an
        excluded path is excluded too.
        """
        excluded = {tied[p] for p in exclude}
        fixed = {}
        for path, qw in plan.weight_assignments.items():
            if tied[path] in excluded or tied[path] != path:
                continue
            weight = block.get_submodule(path).weight
            dense = _dense(qw)
            fixed[f"{path}.weight"] = dense.reshape(weight.shape).to(
                device, weight.dtype
            )
        return fixed

    def _fit(
        self, block, plan, batches, teacher, group, device, name, index, tied
    ) -> None:
        # distinct noise per block and group (index in the block's groups, so
        # groups of different stages differ too), reproducible across processes
        offset = zlib.crc32(name.encode()) % (1 << 30) + index
        config = replace(self.config, seed=self.config.seed + offset)
        generator = torch.Generator(device).manual_seed(config.seed)
        codes: dict[str, GumbelCodes] = {}
        zero_points = {}
        for path in group.targets:
            qw = plan.weight_assignments[path]
            if not isinstance(qw, QuantizedWeight):
                raise ValueError(f"{path} is not planned as a scalar QuantizedWeight")
            if block.get_submodule(path).weight.dim() != 2:
                raise ValueError(
                    f"GSQ fits 2-D weights; {path} has "
                    f"{tuple(block.get_submodule(path).weight.shape)}"
                )
            levels, scale, qmin, qmax, zp = _scalar_parts(qw.on_scheme_device())
            shape = tuple(block.get_submodule(path).weight.shape)
            if tuple(levels.shape) != shape:
                raise ValueError(
                    f"GSQ needs scales per row of the weight; {path} has a "
                    f"{list(qw.scheme.calibration_data_shape)} scheme for a "
                    f"{list(shape)} weight"
                )
            mode = candidate_mode(qmax - qmin + 1, config)
            codes[path] = GumbelCodes(
                levels.to(device), scale.to(device), qmin, qmax, mode, config, generator
            )
            zero_points[path] = zp
        dtypes = {
            path: block.get_submodule(path).weight.dtype for path in group.targets
        }
        fixed = self._fixed_weights(block, plan, set(group.targets), device, tied)

        cache = self.cache_device or device
        # Inputs wait where the targets wait, so a step moves nothing when
        # both stay on the forward device.
        inputs = [move_batch(batch, cache) for batch in batches]
        with torch.no_grad():
            reference = teacher()
            targets = [
                _objective_output(
                    reference, group.objective, {}, move_batch(batch, device)
                ).to(cache)
                for batch in inputs
            ]
        # Only the cached targets need the teacher; the pipeline keeps it on
        # the host between uses, so it gives the fit its device memory back.
        reference.cpu()

        def loss(weights: Mapping[str, torch.Tensor], i: int) -> torch.Tensor:
            params = dict(fixed)
            for path, w in weights.items():
                params[f"{path}.weight"] = w.to(dtypes[path])
            out = _objective_output(
                block, group.objective, params, move_batch(inputs[i], device)
            )
            target = targets[i].to(out.device)
            return (out.float() - target.float()).pow(2).mean()

        # Both sides are judged as the export decodes them: the start is the
        # GPTQ result as written, not its float32 masters. The fit itself
        # starts from the stored scales.
        def shipped(levels: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return {
                p: levels[p].float()
                * c._expand(
                    _shipped_scale(
                        c.scale.data, plan.weight_assignments[p], max(-c.qmin, c.qmax)
                    )
                )
                for p, c in codes.items()
            }

        begin = shipped({p: c.init for p, c in codes.items()})
        for p, c in codes.items():
            qw = plan.weight_assignments[p]
            if _stores_f16(qw) and not _packable(qw.scheme):
                # the packer refuses the start; the adapter then installs it
                # at full precision, which a fit must beat to be kept
                begin[p] = c.initial()
        start = evaluate_codes(begin, loss, len(batches))
        for path, c in codes.items():
            stored = _stored_scale(c.scale.data, plan.weight_assignments[path])
            c.scale.data.copy_(stored)
        label = f"{name} {'|'.join(group.targets)}"
        history = fit_gumbel_codes(
            codes,
            loss,
            len(batches),
            config,
            generator=generator,
            log=lambda line: LOGGER.info("GSQ %s: %s", label, line),
        )
        final = evaluate_codes(
            shipped({p: c.hard_levels() for p, c in codes.items()}), loss, len(batches)
        )
        # Written as stored: f16, an underflow below the f16 range.
        for path, c in codes.items():
            c.scale.data.copy_(
                _stored_scale(c.scale.data, plan.weight_assignments[path])
            )
        # On a tie the GPTQ codes stay: fitted codes that change nothing
        # measurable are only noise.
        # A non-finite start (a start the packer refuses is judged at full
        # precision, so an overflow in the forward itself) loses to any finite
        # fit; a non-finite fit never wins.
        kept = math.isfinite(final) and (
            not self.keep_better or not math.isfinite(start) or final < start
        )
        LOGGER.info(
            "GSQ %s: start %.4e -> fitted %.4e (%s)",
            label,
            start,
            final,
            "kept" if kept else "start codes kept",
        )
        self.history.append(
            {
                "block": name,
                "targets": group.targets,
                "start_loss": start,
                "fitted_loss": final,
                "train_loss": history,
                "kept": kept,
                "seed": config.seed,
            }
        )
        if kept:
            for path, c in codes.items():
                fitted = _write_back(
                    plan.weight_assignments[path], c, zero_points[path]
                )
                # every path of a tied weight, so the adapter keeps the tie
                for alias, first in tied.items():
                    if first == tied[path]:
                        plan.weight_assignments[alias] = fitted
