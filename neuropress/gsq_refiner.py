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
from dataclasses import dataclass, field, fields, replace
from typing import Any

import torch
from torch import nn
from torch.func import functional_call
from torch_to_nnef.tensor.quant import QTensor

from .adapter import check_one_entry_per_module, installed, installed_weight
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
from .qscheme import ZpScaleScheme
from .qscheme.group import QSchemeGroup

LOGGER = logging.getLogger(__name__)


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

    def __post_init__(self) -> None:
        if isinstance(self.targets, str):
            raise ValueError(
                "GSQGroup targets is a tuple of module paths "
                f"(GSQGroup(({self.targets!r},))), not a path"
            )
        try:
            # materialized, so that checking a one-shot iterable does not use it up
            targets = tuple(self.targets)
        except TypeError:
            raise ValueError(
                "GSQGroup targets is a tuple of module paths "
                f'(GSQGroup(("a", "b"))), not {self.targets!r}'
            ) from None
        if not targets:
            raise ValueError("GSQGroup needs at least one target")
        if not isinstance(self.objective, str):
            raise ValueError(
                'GSQGroup objective is a module path (str; "" is the block), '
                f"not {self.objective!r}"
            )
        if not all(isinstance(t, str) for t in targets):
            raise ValueError(
                f"GSQGroup targets are module paths (str), not {targets!r}"
            )
        object.__setattr__(self, "targets", targets)


def _checked_groups(groups: Any) -> tuple[GSQGroup, ...]:
    """*groups* as a tuple of :class:`GSQGroup`, refusing anything else."""
    if isinstance(groups, GSQGroup):
        raise ValueError(
            "GSQ groups is a tuple of GSQGroup ((GSQGroup(...),)), not a single group"
        )
    try:
        groups = tuple(groups)
    except TypeError:
        raise ValueError(
            f"GSQ groups is a tuple of GSQGroup ((GSQGroup(...),)), not {groups!r}"
        ) from None
    if not all(isinstance(g, GSQGroup) for g in groups):
        raise ValueError(f"GSQ groups must all be GSQGroup, got {groups!r}")
    return groups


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
    # Untied: each name gets only its own value, as the adapter gives each
    # listed module its own tensor and leaves an unlisted tied sibling alone.
    if not params:
        return call_batch(model, batch)
    params = _one_name_per_tensor(model, params)
    if isinstance(batch, dict):
        return functional_call(model, params, (), batch, tie_weights=False)
    if isinstance(batch, list | tuple):
        return functional_call(model, params, tuple(batch), tie_weights=False)
    return functional_call(model, params, (batch,), tie_weights=False)


def _one_name_per_tensor(
    model: nn.Module, params: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """*params* with one name per module attribute.

    A module registered under two names would otherwise be swapped twice by
    ``functional_call``, whose restore then leaves the swapped-in tensor in
    the module. Both names carry one value (one module takes one plan entry).
    """
    kept: dict[str, torch.Tensor] = {}
    seen: set[tuple[int, str]] = set()
    for key, value in params.items():
        path, _, attr = key.rpartition(".")
        owner = (id(model.get_submodule(path)), attr)
        if owner not in seen:
            seen.add(owner)
            kept[key] = value
    return kept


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


# (entry id, install kind) -> (the entry, kept alive so its id is not reused;
# what it installs)
Packed = dict[tuple[int, str], tuple[Any, tuple[torch.Tensor | None, bool]]]


def _packed(
    memo: Packed, entry: QuantizedWeight, name: str, module: nn.Module
) -> tuple[torch.Tensor | None, bool]:
    """:func:`installed` for a plan entry, packed once per stage.

    Keyed by the entry and install kind, as paths sharing both share what is
    installed. Held on the host: a scheme on the accelerator would otherwise
    keep an extra dense copy of the stage there for every fit.
    """
    key = (id(entry), _install_kind(entry, module))
    held = memo.get(key)
    if held is None or held[0] is not entry:
        dense, packed = installed(entry, name, module)
        held = memo[key] = (entry, (None if dense is None else dense.cpu(), packed))
    return held[1]


def _install_kind(entry: Any, module: nn.Module) -> str:
    """How the adapter installs *entry* on *module*: split, or one tensor.

    One entry installs alike only on modules of one kind: a mixed entry splits
    a linear into branches but converts any other module to one tensor.
    """
    if (
        isinstance(entry, QuantizedWeight)
        and isinstance(entry.scheme, QSchemeGroup)
        and isinstance(module, nn.Linear)
    ):
        return "split"
    return "tensor"


def _dense(
    assignment: Any, name: str, module: nn.Module, memo: Packed | None = None
) -> torch.Tensor:
    """The weight a plan entry gives the adapted *module*, as a plain tensor.

    Scalar plans go through the adapter's own packing and decode as the export
    ships them, at full precision where the packer refuses them (see
    :func:`installed`); VQ and packed trellis plans are torch_to_nnef
    QTensors and decompress; a plain tensor is the replacement weight itself.
    """
    if isinstance(assignment, QuantizedWeight):
        dense, _ = _packed({} if memo is None else memo, assignment, name, module)
        return module.weight.detach() if dense is None else dense
    if isinstance(assignment, QTensor):
        return assignment.decompress()
    return assignment


def _tied_paths(
    block: nn.Module, plan: QuantizationPlan, memo: Packed | None = None
) -> dict[str, str]:
    """Each planned path, mapped to the first that the adapter installs alike.

    The adapter shares what it installs between paths with one plan entry and
    one install kind (see :func:`_install_kind`), whether or not their weights
    were tied (estimators give a tied alias its
    target's entry); a tied path with an entry of its own gets its own tensor,
    so it is not tied here. Where an entry installs nothing, each module keeps
    its own weight, so only paths sharing that weight are tied. Paths that are
    not modules with a weight are left out, as the adapter skips them.
    """
    memo = {} if memo is None else memo
    modules = {}
    for path in plan.weight_assignments:
        module = _submodule(block, path)
        if isinstance(getattr(module, "weight", None), torch.Tensor):
            modules[path] = module
    check_one_entry_per_module(modules, plan.weight_assignments)
    first: dict[Any, str] = {}
    tied = {}
    for path, module in modules.items():
        entry = plan.weight_assignments[path]
        installs = (
            not isinstance(entry, QuantizedWeight)
            or _packed(memo, entry, path, module)[0] is not None
        )
        kind = _install_kind(entry, module)
        key = (id(entry), kind) if installs else (id(module.weight), id(entry))
        tied[path] = first.setdefault(key, path)
    return tied


def _submodule(block: nn.Module, path: str) -> nn.Module | None:
    try:
        return block.get_submodule(path)
    except AttributeError:
        return None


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
        # materialized first, so that checking a one-shot iterable does not use
        # it up, and the repr that fingerprints checkpoints names the groups
        if isinstance(self.groups, Mapping):
            self.groups = {p: _checked_groups(g) for p, g in self.groups.items()}
            choices = list(self.groups.values())
        else:
            self.groups = _checked_groups(self.groups)
            choices = [self.groups]
        for groups in choices:
            seen: set[str] = set()
            for group in groups:
                if seen & set(group.targets):
                    raise ValueError("GSQ groups need distinct targets")
                seen.update(group.targets)

    def fingerprint(self, name: str) -> str:
        """The settings that change block *name*'s result, for its checkpoint.

        Only that block's groups enter it, so editing another block pattern's
        groups leaves this block's checkpoint valid. A block no pattern
        matches is keyed as such rather than refused here: one that runs no
        stages never reaches the refiner, and one that does is refused there.
        """
        settings = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.repr and f.name != "groups"
        }
        try:
            groups: Any = self._groups(name)
        except ValueError:
            groups = "no pattern matches"
        return repr({"type": type(self).__name__, "groups": groups, **settings})

    def needs_teacher(self, name: str) -> bool:
        """Whether block *name* has groups to fit, and so needs the float block."""
        return bool(self._groups(name))

    def _groups(self, name: str) -> tuple[GSQGroup, ...]:
        """The groups of block *name*."""
        return tuple(for_block(self.groups, name, "GSQ groups"))

    def _check_paths(
        self,
        block: nn.Module,
        groups: tuple[GSQGroup, ...],
        fitted: set[int] = frozenset(),
    ) -> None:
        """Fail on a group path the block does not have, rather than skip it.

        Paths resolve one by one, so a module registered under two names is
        found under either; a target must also have a weight to fit, unless
        its group (index in *fitted*) was handled by an earlier stage, whose
        adapter may have replaced it with a module without one.
        """
        for index, group in enumerate(groups):
            for path in (*group.targets, group.objective):
                try:
                    module = block.get_submodule(path)
                except AttributeError:
                    raise ValueError(
                        f"GSQ group path {path!r} is not in the block"
                    ) from None
                if (
                    index not in fitted
                    and path in group.targets
                    and not isinstance(getattr(module, "weight", None), torch.Tensor)
                ):
                    raise ValueError(f"GSQ target {path!r} has no weight to fit")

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
        done = self._handled.setdefault(name, set())
        self._check_paths(block, block_groups, done)
        planned = set(plan.weight_assignments)
        # Targets the estimator kept float stay float; the rest of the group
        # is still fitted around them.
        handled = planned | set(plan.kept_float)
        if not any(set(g.targets) & handled for g in block_groups):
            return  # nothing of this stage is in a group: no packing to judge
        # each plan entry packed once for the stage: ties, fixed weights, starts
        memo: Packed = {}
        tied = _tied_paths(block, plan, memo)
        fitted_by: dict[str, tuple[str, ...]] = {}
        groups = []
        for index, group in enumerate(block_groups):
            # one target per tied weight: the first the group lists
            by_weight: dict[str, str] = {}
            for t in group.targets:
                if t in planned:
                    if t not in tied:
                        raise ValueError(f"GSQ target {t!r} has no weight to fit")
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
                    block,
                    plan,
                    batches,
                    teacher,
                    group,
                    device,
                    name,
                    index,
                    tied,
                    memo,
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
        memo: Packed,
    ) -> dict[str, torch.Tensor]:
        """Planned weights outside *exclude*, as the adapter will install them.

        Each path gets its own value, installed once per tied weight; a path
        tied to an excluded one is excluded too.
        """
        excluded = {tied[p] for p in exclude}
        installed: dict[str, torch.Tensor] = {}
        fixed = {}
        for path, first in tied.items():
            if first in excluded:
                continue
            if first not in installed:
                module = block.get_submodule(first)
                dense = _dense(plan.weight_assignments[first], first, module, memo)
                installed[first] = dense.reshape(module.weight.shape).to(
                    device, module.weight.dtype
                )
            fixed[f"{path}.weight"] = installed[first]
        return fixed

    def _fit(
        self, block, plan, batches, teacher, group, device, name, index, tied, memo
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
        fixed = self._fixed_weights(block, plan, set(group.targets), device, tied, memo)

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

        aliases = {
            path: [a for a, first in tied.items() if first == tied[path]]
            for path in group.targets
        }

        def loss(weights: Mapping[str, torch.Tensor], i: int) -> torch.Tensor:
            params = dict(fixed)
            for path, w in weights.items():
                for alias in aliases[path]:
                    params[f"{alias}.weight"] = w.to(dtypes[path])
            out = _objective_output(
                block, group.objective, params, move_batch(inputs[i], device)
            )
            target = targets[i].to(out.device)
            return (out.float() - target.float()).pow(2).mean()

        modules = {p: block.get_submodule(p) for p in codes}

        def installed(
            entries: Mapping[str, QuantizedWeight],
        ) -> tuple[dict[str, torch.Tensor], bool]:
            """Weights as the adapter installs *entries*; whether all packed."""
            weights, packed = {}, True
            for p, qw in entries.items():
                w, ok = installed_weight(qw, p, modules[p])
                weights[p] = w.reshape(codes[p].init.shape).float().to(device)
                packed = packed and ok
            return weights, packed

        # Both sides are judged as the export ships them, through the
        # adapter's own packing: the start is the GPTQ result as written (at
        # full precision where the packer refuses it, as the adapter then
        # installs it), not its float32 masters.
        begin = {}
        for p in codes:
            dense = _dense(plan.weight_assignments[p], p, modules[p], memo)
            begin[p] = dense.reshape(codes[p].init.shape).float().to(device)
        start = evaluate_codes(begin, loss, len(batches))
        label = f"{name} {'|'.join(group.targets)}"
        history = fit_gumbel_codes(
            codes,
            loss,
            len(batches),
            config,
            generator=generator,
            log=lambda line: LOGGER.info("GSQ %s: %s", label, line),
        )
        fitted = {
            p: _write_back(plan.weight_assignments[p], c, zero_points[p])
            for p, c in codes.items()
        }
        judged, packed = installed(fitted)
        # Fitted codes the packer refuses would ship as a float layer, which
        # is not a quantized fit: they are never kept.
        final = evaluate_codes(judged, loss, len(batches)) if packed else math.inf
        # On a tie the GPTQ codes stay: fitted codes that change nothing
        # measurable are only noise.
        # A non-finite start (an overflow in the forward itself) loses to any
        # finite fit; a non-finite fit never wins.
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
            for path in codes:
                replaced = plan.weight_assignments[path]
                # every path sharing the entry, so the adapter keeps the tie
                for alias in aliases[path]:
                    plan.weight_assignments[alias] = fitted[path]
                # what the replaced entry packed to is not used again
                for key in [k for k, (e, _) in memo.items() if e is replaced]:
                    del memo[key]
